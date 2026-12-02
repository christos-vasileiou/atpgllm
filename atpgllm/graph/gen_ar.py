"""Track 1, Design E2: Autoregressive (AR) Pointer–Value Decoder.

Runs the exact ``SweepEncoder`` + ``RoleQueryFormer`` of Model A **once** per fault,
then generates the minimal-care test vector step-by-step with a lightweight 4-layer
causal Transformer decoder whose output is a **joint ``2|PI| + 1`` pointer distribution**
over ``{(pi, 0), (pi, 1) for all unchosen PIs} ∪ {<STOP>}``.

Key properties:
- Zero port-name hallucination: pointers index the graph's actual PI nodes directly.
- Zero duplicate port picks: once PI ``p`` is selected, both ``(p, 0)`` and ``(p, 1)``
  are masked to ``-inf`` for all subsequent steps.
- Exact joint probability factorization: supports greedy (``pass@1``), Beam Search
  (``B=16``), and Nucleus/Temperature sampling (``N=16``) on the cached encoder memory.
- Supports both **E2-Topo** (care bits sorted by shortest hop distance to the fault)
  and **E2-Perm** (random permutation per training step, order-agnostic AR).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.retest_qformer import RoleQueryFormer, anti_collapse, soft_pointer_bce
from atpgllm.graph.sweep_encoder import SweepEncoder


class CausalPointerBlock(nn.Module):
    """Pre-norm causal Transformer decoder block with GEGLU FFN (LayerNorm only)."""

    def __init__(self, d_model: int = 512, nhead: int = 8, ffn_dim: int = 2048, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_q_norm = nn.LayerNorm(d_model)
        self.cross_kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.ffn_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.ffn_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,                              # [B, T, D]
        memory: Tensor,                         # [B, M, D]
        memory_valid: Optional[Tensor] = None,  # [B, M] True = valid
    ) -> Tensor:
        T = x.size(1)
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=1)

        h = self.self_norm(x)
        h, _ = self.self_attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(h)

        q = self.cross_q_norm(x)
        kv = self.cross_kv_norm(memory)
        kpm = (~memory_valid) if memory_valid is not None else None
        h, _ = self.cross_attn(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        x = x + self.dropout(h)

        h = self.ffn_norm(x)
        h = self.ffn_down(self.act(self.ffn_gate(h)) * self.ffn_up(h))
        x = x + self.dropout(h)
        return x


class ARPointerValueDecoder(nn.Module):
    """4-layer causal Transformer decoder emitting joint ``(pi, bit)`` or ``<STOP>`` pointers."""

    def __init__(
        self,
        d_model: int = 512,
        num_layers: int = 4,
        nhead: int = 8,
        ffn_dim: Optional[int] = None,
        max_steps: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps
        ffn_dim = ffn_dim or 4 * d_model

        self.bos_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.stop_key = nn.Parameter(torch.randn(d_model) * 0.02)
        self.val_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Embedding(max_steps + 2, d_model)

        self.blocks = nn.ModuleList([
            CausalPointerBlock(d_model=d_model, nhead=nhead, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.ptr_q = nn.Linear(d_model, d_model)
        self.ptr_k = nn.Linear(d_model, d_model)

    def build_pointer_keys(
        self,
        pi_mem: Tensor,    # [B, P_max, D]
        pi_valid: Tensor,  # [B, P_max] bool
    ) -> Tuple[Tensor, Tensor]:
        """Build ``2*P_max + 1`` candidate pointer keys: ``[(p,0), (p,1), ..., <STOP>]``."""
        B, P, D = pi_mem.shape
        v0 = self.val_emb.weight[0].view(1, 1, D)
        v1 = self.val_emb.weight[1].view(1, 1, D)
        k0 = self.ptr_k(pi_mem + v0)                      # [B, P, D]
        k1 = self.ptr_k(pi_mem + v1)                      # [B, P, D]
        # Interleave so action id = 2 * p + bit
        pair_k = torch.stack([k0, k1], dim=2).reshape(B, 2 * P, D)
        stop_k = self.ptr_k(self.stop_key).view(1, 1, D).expand(B, 1, D)
        keys = torch.cat([pair_k, stop_k], dim=1)         # [B, 2*P + 1, D]

        pair_valid = pi_valid.unsqueeze(-1).expand(B, P, 2).reshape(B, 2 * P)
        stop_valid = torch.ones((B, 1), dtype=torch.bool, device=pi_valid.device)
        valid = torch.cat([pair_valid, stop_valid], dim=1)
        return keys, valid

    def forward_steps(
        self,
        step_embeds: Tensor,        # [B, T, D]
        memory: Tensor,             # [B, M, D]
        memory_valid: Tensor,       # [B, M]
        pointer_keys: Tensor,       # [B, 2*P + 1, D]
        pointer_valid: Tensor,      # [B, 2*P + 1]
    ) -> Tensor:
        """Return raw pointer logits ``[B, T, 2*P + 1]`` (invalid slots masked to -1e9)."""
        B, T, _ = step_embeds.shape
        pos = torch.arange(T, device=step_embeds.device).clamp(max=self.max_steps + 1)
        x = step_embeds + self.pos_emb(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x, memory, memory_valid)
        h = self.out_norm(x)
        q = self.ptr_q(h)
        logits = torch.einsum("btd,bkd->btk", q, pointer_keys) / math.sqrt(self.d_model)
        logits = logits.masked_fill(~pointer_valid.unsqueeze(1), -1e9)
        return logits


def _dense(batch: Batch, name: str, dtype=None) -> Tensor:
    val, _ = to_dense_batch(getattr(batch, name), batch.batch)
    return val if dtype is None else val.to(dtype)


class ARPointerValueATPG(nn.Module):
    """Design E2: Cached ``SweepEncoder`` + ``RoleQueryFormer`` + Causal Pointer–Value Decoder."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        *,
        node_dim: int = 256,
        sweep_heads: int = 4,
        sweep_rounds: int = 1,
        q_hidden: int = 512,
        q_layers: int = 6,
        slots: int = 4,
        dec_layers: int = 4,
        dec_heads: int = 8,
        max_steps: int = 96,
        local_features: bool = False,
        ar_order: str = "topo",
        dual: bool = False,
    ) -> None:
        super().__init__()
        self.ar_order = ar_order
        self.max_steps = max_steps
        self.encoder = SweepEncoder(
            vocab,
            node_dim=node_dim,
            heads=sweep_heads,
            rounds=sweep_rounds,
            dual=dual,
            local_features=local_features,
        )
        self.sp_head = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
            nn.Linear(node_dim, 1),
        )
        self.q_former = RoleQueryFormer(
            d_node=node_dim,
            hidden_dim=q_hidden,
            slots_per_role=slots,
            num_layers=q_layers,
        )
        self.decoder = ARPointerValueDecoder(
            d_model=q_hidden,
            num_layers=dec_layers,
            nhead=dec_heads,
            max_steps=max_steps,
        )

    def encode(self, batch: Batch) -> Dict[str, Tensor]:
        """Run ``SweepEncoder`` + ``RoleQueryFormer`` once and build dense PI memory."""
        enc = self.encoder(batch)
        queries = self.q_former(enc["node_embs"], batch.batch, batch.fault_feats)
        nodes = self.q_former.last["nodes"]           # [B, N_max, H]
        node_mask = self.q_former.last["node_mask"]   # [B, N_max]
        B, _, H = nodes.shape

        memory = torch.cat([nodes, queries], dim=1)   # [B, N_max + Q, H]
        q_valid = torch.ones((B, queries.size(1)), dtype=torch.bool, device=nodes.device)
        memory_valid = torch.cat([node_mask, q_valid], dim=1)

        # Pack PI nodes per graph into a dense [B, P_max, H] tensor for compact pointer indexing
        pi_mask_dense = _dense(batch, "pi_node_mask").bool() & node_mask
        pi_counts = pi_mask_dense.sum(dim=1)
        p_max = max(1, int(pi_counts.max().item()))
        pi_mem = nodes.new_zeros((B, p_max, H))
        pi_valid = torch.zeros((B, p_max), dtype=torch.bool, device=nodes.device)
        pi_node_ids = torch.full((B, p_max), -1, dtype=torch.long, device=nodes.device)

        for b in range(B):
            idxs = torch.nonzero(pi_mask_dense[b], as_tuple=False).flatten()
            k = idxs.numel()
            if k > 0:
                pi_mem[b, :k] = nodes[b, idxs]
                pi_valid[b, :k] = True
                pi_node_ids[b, :k] = idxs

        return {
            "enc": enc,
            "queries": queries,
            "nodes": nodes,
            "node_mask": node_mask,
            "memory": memory,
            "memory_valid": memory_valid,
            "pi_mem": pi_mem,
            "pi_valid": pi_valid,
            "pi_node_ids": pi_node_ids,
        }

    def _build_training_sequences(
        self,
        batch: Batch,
        ctx: Dict[str, Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Build teacher-forced input embeddings, targets, and already-picked masks."""
        pi_mem = ctx["pi_mem"]            # [B, P_max, H]
        pi_node_ids = ctx["pi_node_ids"]  # [B, P_max]
        pi_valid = ctx["pi_valid"]        # [B, P_max]
        B, P, H = pi_mem.shape
        device = pi_mem.device
        stop_id = 2 * P

        cls_dense = _dense(batch, "pattern_class").long()  # [B, N_max]
        hops_dense = _dense(batch, "fault_hops").long() if hasattr(batch, "fault_hops") else None

        seqs: List[List[Tuple[int, int]]] = []  # per graph: [(local_pi_idx, bit), ...]
        for b in range(B):
            care_items: List[Tuple[int, int, int]] = []  # (sort_key, local_pi, bit)
            k = int(pi_valid[b].sum().item())
            for p_loc in range(k):
                nid = int(pi_node_ids[b, p_loc].item())
                c = int(cls_dense[b, nid].item())
                if c in (0, 1):
                    hop = int(hops_dense[b, nid].item()) if hops_dense is not None else p_loc
                    care_items.append((hop, p_loc, c))
            if self.ar_order == "perm":
                if len(care_items) > 1:
                    perm = torch.randperm(len(care_items)).tolist()
                    care_items = [care_items[i] for i in perm]
            else:
                care_items.sort(key=lambda item: (item[0], item[1]))
            seqs.append([(p_loc, c) for _, p_loc, c in care_items[: self.max_steps]])

        max_t = max(len(s) for s in seqs) + 1  # +1 for <STOP>
        step_embeds = pi_mem.new_zeros((B, max_t, H))
        targets = torch.full((B, max_t), -100, dtype=torch.long, device=device)
        # Mask out already-selected PIs at each step t: [B, max_t, 2*P + 1] True = forbidden
        used_mask = torch.zeros((B, max_t, 2 * P + 1), dtype=torch.bool, device=device)

        for b, seq in enumerate(seqs):
            step_embeds[b, 0] = self.decoder.bos_emb
            picked: List[int] = []
            for t, (p_loc, bit) in enumerate(seq):
                for prev_p in picked:
                    used_mask[b, t, 2 * prev_p] = True
                    used_mask[b, t, 2 * prev_p + 1] = True
                targets[b, t] = 2 * p_loc + bit
                picked.append(p_loc)
                step_embeds[b, t + 1] = pi_mem[b, p_loc] + self.decoder.val_emb.weight[bit]
            t_stop = len(seq)
            for prev_p in picked:
                used_mask[b, t_stop, 2 * prev_p] = True
                used_mask[b, t_stop, 2 * prev_p + 1] = True
            targets[b, t_stop] = stop_id

        return step_embeds, targets, used_mask, torch.tensor([len(s) for s in seqs], device=device)

    def compute_losses(self, batch: Batch) -> Dict[str, Tensor]:
        ctx = self.encode(batch)
        keys, ptr_valid = self.decoder.build_pointer_keys(ctx["pi_mem"], ctx["pi_valid"])
        step_embeds, targets, used_mask, _ = self._build_training_sequences(batch, ctx)

        logits = self.decoder.forward_steps(
            step_embeds, ctx["memory"], ctx["memory_valid"], keys, ptr_valid
        )  # [B, T, 2*P + 1]
        logits = logits.masked_fill(used_mask, -1e9)

        loss_ar = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)

        # Standard auxiliary supervision on encoder & Q-Former
        enc = ctx["enc"]
        queries = ctx["queries"]
        nodes = ctx["nodes"]
        node_mask = ctx["node_mask"]
        sp_pred = self.sp_head(enc["node_embs"]).squeeze(-1)
        sp_m = batch.sp_mask
        loss_sp = F.mse_loss(torch.sigmoid(sp_pred[sp_m]), batch.sp_target[sp_m]) if sp_m.any() else sp_pred.sum() * 0.0
        loss_path = soft_pointer_bce(
            self.q_former.pointer_logits("path", queries, nodes),
            _dense(batch, "path_target"),
            _dense(batch, "gate_target_mask") & node_mask,
        )
        loss_obs = soft_pointer_bce(
            self.q_former.pointer_logits("obs", queries, nodes),
            _dense(batch, "obs_target"),
            _dense(batch, "po_target_mask") & node_mask,
        )
        ac = anti_collapse(queries)
        loss_ac = ac["variance"] + 0.04 * ac["covariance"] + ac["within"]

        return {
            "ar_nll": loss_ar,
            "sp": loss_sp,
            "path": loss_path,
            "obs": loss_obs,
            "anti_collapse": loss_ac,
        }

    @torch.no_grad()
    def sample_vectors(
        self,
        graph: Data,
        inputs: Sequence[str],
        *,
        num_samples: int = 16,
        mode: str = "sample",
        temperature: float = 0.8,
        top_p: float = 0.95,
        device: torch.device = torch.device("cpu"),
    ) -> List[Dict[str, Any]]:
        """Encode ONCE, then decode ``num_samples`` joint test vectors via greedy + beam/nucleus.

        - Vector 0 is always exact **greedy** decoding (``pass@1``).
        - Remaining vectors come from either ``beam`` search (width ``num_samples``) or
          nucleus/temperature ``sample`` (all decoded in parallel on the cached memory).
        """
        self.eval()
        batch = Batch.from_data_list([graph]).to(device)
        ctx = self.encode(batch)
        pi_mem = ctx["pi_mem"]            # [1, P, H]
        pi_valid = ctx["pi_valid"]        # [1, P]
        pi_node_ids = ctx["pi_node_ids"]  # [1, P]
        P = int(pi_valid[0].sum().item())
        if P == 0:
            return [{name: "x" for name in inputs} for _ in range(num_samples)]

        keys_1, ptr_valid_1 = self.decoder.build_pointer_keys(pi_mem[:, :P], pi_valid[:, :P])
        mem_1 = ctx["memory"]
        mem_valid_1 = ctx["memory_valid"]
        stop_id = 2 * P
        max_len = min(self.max_steps, P)

        names = list(graph.node_names)
        pi_names = [names[int(pi_node_ids[0, p].item())] for p in range(P)]

        def _seq_to_vec(seq: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
            vec: Dict[str, Any] = {name: "x" for name in inputs}
            for p_loc, bit in seq:
                pname = pi_names[p_loc]
                if pname in vec:
                    vec[pname] = int(bit)
            return vec

        if mode == "beam":
            # Exact batched beam search of width num_samples (beam 0 = top beam; also ensure greedy first)
            greedy_vec = self._batched_sample(
                mem_1, mem_valid_1, pi_mem[:, :P], keys_1, ptr_valid_1,
                num_samples=1, max_len=max_len, stop_id=stop_id,
                temperature=1.0, top_p=1.0, force_greedy_zero=True,
            )[0]
            beams = self._beam_search(
                mem_1, mem_valid_1, pi_mem[:, :P], keys_1, ptr_valid_1,
                beam_size=num_samples, max_len=max_len, stop_id=stop_id,
            )
            out_vecs = [_seq_to_vec(greedy_vec)]
            seen = {tuple(sorted(greedy_vec))}
            for bseq in beams:
                if len(out_vecs) >= num_samples:
                    break
                k = tuple(sorted(bseq))
                if k not in seen:
                    seen.add(k)
                    out_vecs.append(_seq_to_vec(bseq))
            while len(out_vecs) < num_samples:
                out_vecs.append(dict(out_vecs[-1]))
            return out_vecs

        seqs = self._batched_sample(
            mem_1, mem_valid_1, pi_mem[:, :P], keys_1, ptr_valid_1,
            num_samples=num_samples, max_len=max_len, stop_id=stop_id,
            temperature=temperature, top_p=top_p, force_greedy_zero=True,
        )
        return [_seq_to_vec(s) for s in seqs]

    def _batched_sample(
        self,
        mem_1: Tensor,
        mem_valid_1: Tensor,
        pi_mem_1: Tensor,
        keys_1: Tensor,
        ptr_valid_1: Tensor,
        *,
        num_samples: int,
        max_len: int,
        stop_id: int,
        temperature: float,
        top_p: float,
        force_greedy_zero: bool,
    ) -> List[List[Tuple[int, int]]]:
        device = mem_1.device
        H = mem_1.size(-1)
        K = keys_1.size(1)

        mem = mem_1.expand(num_samples, -1, -1)
        mem_valid = mem_valid_1.expand(num_samples, -1)
        keys = keys_1.expand(num_samples, -1, -1)
        ptr_valid = ptr_valid_1.expand(num_samples, -1)

        step_embeds = self.decoder.bos_emb.view(1, 1, H).expand(num_samples, 1, H).clone()
        used = torch.zeros((num_samples, K), dtype=torch.bool, device=device)
        finished = torch.zeros(num_samples, dtype=torch.bool, device=device)
        seqs: List[List[Tuple[int, int]]] = [[] for _ in range(num_samples)]
        tau = max(1e-3, float(temperature))

        for _ in range(max_len):
            if finished.all():
                break
            logits_all = self.decoder.forward_steps(step_embeds, mem, mem_valid, keys, ptr_valid)
            logits = logits_all[:, -1, :].masked_fill(used, -1e9)  # [B, K]

            next_emb = step_embeds.new_zeros((num_samples, 1, H))
            for b in range(num_samples):
                if finished[b]:
                    continue
                row_l = logits[b]
                if b == 0 and force_greedy_zero:
                    act = int(row_l.argmax().item())
                else:
                    probs = F.softmax(row_l / tau, dim=-1)
                    if top_p < 1.0:
                        sorted_p, sorted_idx = probs.sort(descending=True)
                        cum = sorted_p.cumsum(dim=-1)
                        keep = (cum - sorted_p) <= top_p
                        keep[0] = True
                        filt = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                        filt = filt / filt.sum().clamp(min=1e-12)
                        pick = int(torch.multinomial(filt, 1).item())
                        act = int(sorted_idx[pick].item())
                    else:
                        act = int(torch.multinomial(probs, 1).item())
                if act == stop_id:
                    finished[b] = True
                else:
                    p_loc, bit = act // 2, act % 2
                    seqs[b].append((p_loc, bit))
                    used[b, 2 * p_loc] = True
                    used[b, 2 * p_loc + 1] = True
                    next_emb[b, 0] = pi_mem_1[0, p_loc] + self.decoder.val_emb.weight[bit]
            step_embeds = torch.cat([step_embeds, next_emb], dim=1)
        return seqs

    def _beam_search(
        self,
        mem_1: Tensor,
        mem_valid_1: Tensor,
        pi_mem_1: Tensor,
        keys_1: Tensor,
        ptr_valid_1: Tensor,
        *,
        beam_size: int,
        max_len: int,
        stop_id: int,
    ) -> List[List[Tuple[int, int]]]:
        device = mem_1.device
        H = mem_1.size(-1)
        K = keys_1.size(1)

        # Each beam: (score, seq, used_mask[K], finished, embeds[1, T, H])
        bos = self.decoder.bos_emb.view(1, 1, H)
        beams = [(0.0, [], torch.zeros(K, dtype=torch.bool, device=device), False, bos)]

        for _ in range(max_len):
            active_idx = [i for i, b in enumerate(beams) if not b[3]]
            if not active_idx:
                break
            nb = len(active_idx)
            embs = torch.cat([beams[i][4] for i in active_idx], dim=0)
            used = torch.stack([beams[i][2] for i in active_idx], dim=0)
            logits_all = self.decoder.forward_steps(
                embs,
                mem_1.expand(nb, -1, -1),
                mem_valid_1.expand(nb, -1),
                keys_1.expand(nb, -1, -1),
                ptr_valid_1.expand(nb, -1),
            )
            log_probs = F.log_softmax(logits_all[:, -1, :].masked_fill(used, -1e9), dim=-1)

            candidates = [b for b in beams if b[3]]
            k_exp = min(beam_size, K)
            for loc_i, orig_i in enumerate(active_idx):
                score, seq, u_mask, _, b_emb = beams[orig_i]
                top_lp, top_act = log_probs[loc_i].topk(k_exp)
                for lp, act_t in zip(top_lp.tolist(), top_act.tolist()):
                    if lp < -1e8:
                        continue
                    new_score = score + lp
                    if act_t == stop_id:
                        candidates.append((new_score, list(seq), u_mask, True, b_emb))
                    else:
                        p_loc, bit = act_t // 2, act_t % 2
                        nu = u_mask.clone()
                        nu[2 * p_loc] = True
                        nu[2 * p_loc + 1] = True
                        tok = (pi_mem_1[0, p_loc] + self.decoder.val_emb.weight[bit]).view(1, 1, H)
                        candidates.append((new_score, seq + [(p_loc, bit)], nu, False, torch.cat([b_emb, tok], dim=1)))

            candidates.sort(key=lambda item: item[0], reverse=True)
            beams = candidates[:beam_size]

        beams.sort(key=lambda item: item[0], reverse=True)
        return [b[1] for b in beams]


def build_ar_from_args(vocab: GateAttributeVocab, args: Any) -> ARPointerValueATPG:
    a = args if isinstance(args, dict) else vars(args)
    return ARPointerValueATPG(
        vocab,
        node_dim=a.get("node_dim", 256),
        sweep_heads=a.get("sweep_heads", 4),
        sweep_rounds=a.get("sweep_rounds", 1),
        q_hidden=a.get("q_hidden", 512),
        q_layers=a.get("q_layers", 6),
        slots=a.get("slots", 4),
        dec_layers=a.get("dec_layers", 4),
        dec_heads=a.get("dec_heads", 8),
        max_steps=a.get("max_steps", 96),
        local_features=a.get("local_features", False),
        ar_order=a.get("ar_order", "topo"),
        dual=a.get("dual", False),
    )


@torch.no_grad()
def export_joint_hint_entry(
    model: nn.Module,
    graph: Data,
    inputs: Sequence[str],
    outputs: Sequence[str] = (),
    *,
    num_candidates: int = 3,
    mode: str = "beam",
    device: torch.device = torch.device("cpu"),
    compiled: Any = None,
    parsed: Any = None,
    diff_steps: int = 4,
) -> Dict[str, Any]:
    """Export calibrated top-k named-port joint candidate vectors for multimodal prompts.

    Works uniformly with ``ARPointerValueATPG`` (E2) and ``MaskedDiffusionATPG`` (E1/E1-Prop)
    and attaches expected observation PO probabilities from the RoleQueryFormer ``obs`` head.
    """
    model.eval()
    if hasattr(model, "decoder") and isinstance(model.decoder, ARPointerValueDecoder):
        candidates = model.sample_vectors(
            graph, inputs, num_samples=num_candidates, mode=mode, device=device
        )
        batch = Batch.from_data_list([graph]).to(device)
        ctx = model.encode(batch)
        queries, nodes = ctx["queries"], ctx["nodes"]
    else:
        candidates = model.sample_vectors(
            graph,
            inputs,
            num_samples=num_candidates,
            steps=diff_steps,
            device=device,
            compiled=compiled,
            parsed=parsed,
        )
        batch = Batch.from_data_list([graph]).to(device)
        out = model.forward(batch)
        queries, nodes = out["queries"], out["nodes"]

    # Deduplicate candidate vectors while keeping order (candidate 0 is greedy / highest-prob).
    unique: List[Dict[str, Any]] = []
    seen = set()
    for vec in candidates:
        compact = {k: v for k, v in vec.items() if str(v).lower() != "x"}
        sig = tuple(sorted((k, str(v)) for k, v in compact.items()))
        if sig not in seen:
            seen.add(sig)
            unique.append(compact)

    obs_probs: Dict[str, float] = {}
    if outputs and hasattr(model, "q_former") and hasattr(model.q_former, "pointer_logits"):
        obs_logits = model.q_former.pointer_logits("obs", queries, nodes)[0]
        probs = torch.sigmoid(obs_logits).cpu().tolist()
        names = list(getattr(graph, "node_names", ()))
        name_to_p = {names[i]: float(probs[i]) for i in range(min(len(names), len(probs)))}
        for out_name in outputs:
            if out_name in name_to_p:
                obs_probs[out_name] = round(name_to_p[out_name], 4)

    return {
        "hint": unique[0] if unique else {},
        "joint": {
            "candidates": unique[:num_candidates],
            "outputs": obs_probs,
        },
    }
