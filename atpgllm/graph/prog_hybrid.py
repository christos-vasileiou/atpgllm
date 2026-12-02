"""Track 2, Design I1: Simulator-State Hybrid Whole Test-Program Generator.

Takes ONLY ``(netlist G, fault_model m, target_coverage c)`` — no single fault named —
and generates a compact sequence of stuck-at vectors and/or T0->T1 transition pairs:

1. **Fault-free trunk** (``FaultFreeProgramTrunk``): 1 forward + 1 backward
   ``AttentionSweep`` on size-free local features, run ONCE per circuit -> ``H_0 [N, 256]``.
2. **Dynamic state-refresh sweep** at step ``k``: concatenates ``H_0`` with 5 per-node
   simulator fault-drop channels ``(uncovered_sa0, uncovered_sa1, uncovered_t01,
   uncovered_t10, remaining_cov_gap)`` and runs 1 lightweight forward+backward
   ``AttentionSweep`` -> ``H_k [N, 256]``.
3. **ProgramQueryFormer** (seeded by ``task_emb`` + pooled uncovered nodes) +
   **Stop head** + **Entry-type head** (``sa`` vs ``tf``) + **Joint (v0, v1) vector
   decoder** (where ``v1`` is explicitly conditioned on ``v0`` for launch-off-capture
   transitions, with exact log-probabilities for Stage 2 GRPO/GDPO RL compaction).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import ProgramCircuitSample, fast_detect_pair_sa_tf
from atpgllm.graph.models_stage1 import QFormerBlock
from atpgllm.graph.node_encoder import AttributeDecompositionEncoder
from atpgllm.graph.size.trunk import NUM_LOCAL_FEATURES
from atpgllm.graph.sweep_encoder import AttentionSweep, SweepEncoder


class FaultFreeProgramTrunk(nn.Module):
    """Fault-free ``AttentionSweep`` on 6 size-free local features, run once per circuit."""

    def __init__(self, vocab: GateAttributeVocab, node_dim: int = 256, heads: int = 4) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.attr = AttributeDecompositionEncoder.from_vocab(
            vocab,
            per_attr_dim=16,
            structural_dim=NUM_LOCAL_FEATURES,
            context_dim=0,
            hidden_dim=128,
            out_dim=node_dim,
        )
        self.driver_pin_emb = nn.Embedding(vocab.num_pins, node_dim)
        self.sink_pin_emb = nn.Embedding(vocab.num_pins, node_dim)
        self.fwd = AttentionSweep(node_dim, heads)
        self.bwd = AttentionSweep(node_dim, heads)
        self.out = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.LayerNorm(node_dim))

    def edge_vectors(self, data: Any) -> Tensor:
        return self.driver_pin_emb(data.edge_pins[:, 0]) + self.sink_pin_emb(data.edge_pins[:, 1])

    def forward(self, data: Any) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        level, rlevel = SweepEncoder.levels(data)
        src, dst = data.edge_index[0], data.edge_index[1]
        x = self.attr(data.gate_attrs, data.local_feats, None)
        e = self.edge_vectors(data)
        fwd, _ = self.fwd(x, level, src, dst, e)
        bwd, _ = self.bwd(fwd, rlevel, dst, src, e)
        h0 = self.out(torch.cat([fwd, bwd], dim=-1))
        return h0, e, level, rlevel


class ProgramQueryFormer(nn.Module):
    """Lightweight Q-Former (LayerNorm only) seeded by ``task_emb`` + circuit summary."""

    def __init__(
        self,
        d_node: int = 256,
        hidden_dim: int = 384,
        num_queries: int = 16,
        num_layers: int = 4,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.query_emb = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.1)
        self.seed_proj = nn.Sequential(
            nn.Linear(d_node, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.node_in = nn.Sequential(nn.Linear(d_node, hidden_dim), nn.LayerNorm(hidden_dim))
        self.blocks = nn.ModuleList([
            QFormerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=4 * hidden_dim,
                use_cross=((i + 1) % 2 == 0),
                dropout=0.0,
            )
            for i in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_nodes: Tensor,       # [N, d_node]
        seed_vec: Tensor,      # [1, d_node]
    ) -> Tuple[Tensor, Tensor]:
        """Single-circuit forward returning ``(queries [1, Q, H], nodes_h [1, N, H])``."""
        nodes_h = self.node_in(h_nodes).unsqueeze(0)                    # [1, N, H]
        mask = torch.ones((1, h_nodes.size(0)), dtype=torch.bool, device=h_nodes.device)
        seed_h = self.seed_proj(seed_vec).unsqueeze(1)                  # [1, 1, H]
        q = self.query_emb.unsqueeze(0) + seed_h                        # [1, Q, H]
        for blk in self.blocks:
            q = blk(q, graph_kv=nodes_h, graph_kv_mask=mask)
        return self.out_norm(q), nodes_h


class ProgramEntryDecoder(nn.Module):
    """Shared Track 2 entry decoder: emits ``(stop, entry_type, v0, v1)`` with exact log-probs.

    ``v0`` is decoded from ``(nodes_h, queries)`` via a 3-class ``{0, 1, x}`` head.
    ``v1`` is conditioned explicitly on ``v0`` (via a learned embedding + local 1-layer
    cross-attention update across PI nodes) so T0->T1 transition launches are coherent!
    """

    def __init__(self, hidden_dim: int = 384, num_heads: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.stop_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),  # 0=sa, 1=tf
        )
        self.ptr_q = nn.Linear(hidden_dim, hidden_dim)
        self.ptr_k = nn.Linear(hidden_dim, hidden_dim)
        self.v0_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),       # 0, 1, x
        )
        # Condition v1 on chosen v0 assignment
        self.v0_emb = nn.Embedding(3, hidden_dim)
        self.v1_attn_norm = nn.LayerNorm(hidden_dim)
        self.v1_self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.v1_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),       # 0, 1, x
        )

    def _query_context(self, queries: Tensor, nodes_h: Tensor) -> Tensor:
        q = self.ptr_q(queries)                         # [1, Q, H]
        k = self.ptr_k(nodes_h)                         # [1, N, H]
        scores = torch.einsum("bqh,bnh->bqn", q, k) / math.sqrt(self.hidden_dim)
        attn = scores.softmax(dim=1)
        return torch.einsum("bqn,bqh->bnh", attn, queries)  # [1, N, H]

    def forward_v0(self, queries: Tensor, nodes_h: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return ``(stop_logit [1], type_logits [1, 2], v0_logits [1, N, 3], q_ctx [1, N, H])``."""
        q_mean = queries.mean(dim=1)                    # [1, H]
        stop_logit = self.stop_head(q_mean).squeeze(-1) # [1]
        type_logits = self.type_head(q_mean)            # [1, 2]
        q_ctx = self._query_context(queries, nodes_h)   # [1, N, H]
        v0_logits = self.v0_head(torch.cat([nodes_h, q_ctx], dim=-1))
        return stop_logit, type_logits, v0_logits, q_ctx

    def forward_v1(
        self,
        nodes_h: Tensor,       # [1, N, H]
        q_ctx: Tensor,         # [1, N, H]
        v0_cls: Tensor,        # [N] long in {0, 1, 2}
        pi_indices: Tensor,    # [P] long
    ) -> Tensor:
        """Predict ``v1_logits [P, 3]`` on PI nodes conditioned on chosen ``v0_cls``."""
        pi_h = nodes_h[0, pi_indices] + self.v0_emb(v0_cls[pi_indices].clamp(0, 2))  # [P, H]
        h_in = self.v1_attn_norm(pi_h).unsqueeze(0)                                   # [1, P, H]
        h_attn, _ = self.v1_self_attn(h_in, h_in, h_in, need_weights=False)
        pi_h = pi_h + h_attn.squeeze(0)
        return self.v1_head(torch.cat([pi_h, q_ctx[0, pi_indices]], dim=-1))          # [P, 3]


def _dict_to_pi_class(
    vec: Optional[Mapping[str, Any]],
    node_names: Sequence[str],
    pi_mask: Tensor,
    device: torch.device,
) -> Tensor:
    n = len(node_names)
    cls = torch.full((n,), 2, dtype=torch.long, device=device)
    if vec is None:
        return cls
    is_pi = pi_mask.bool().tolist()
    for i, name in enumerate(node_names):
        if not is_pi[i]:
            continue
        raw = vec.get(name, "x")
        if isinstance(raw, int) and raw in (0, 1):
            cls[i] = raw
        elif str(raw).strip() in ("0", "1"):
            cls[i] = int(str(raw).strip())
    return cls


def _pi_class_to_dict(
    cls: Tensor,
    node_names: Sequence[str],
    pi_indices: Sequence[int],
    inputs: Sequence[str],
) -> Dict[str, Any]:
    name_to_idx = {node_names[i]: i for i in pi_indices}
    cls_list = cls.cpu().tolist()
    out: Dict[str, Any] = {}
    for name in inputs:
        idx = name_to_idx.get(name)
        if idx is None:
            out[name] = "x"
        else:
            c = cls_list[idx]
            out[name] = c if c in (0, 1) else "x"
    return out


class CausalPIAutoregressiveDecoder(nn.Module):
    """Chain-rule autoregressive decoder ``P(v0_p | v0_{<p}, H_k, Q)`` over all PIs.

    Whole-circuit test programs assign dense PI vectors rather than sparse single-fault
    care sets. This decoder predicts the 3-class ``{0, 1, x}`` value for PI ``p``
    conditioned on ``(nodes_h[pi_p], q_ctx[pi_p])`` and a causal self-attention summary
    of all previously chosen PI assignments ``{(pi_j, v0_j) : j < p}``.
    """

    def __init__(self, hidden_dim: int = 384, num_layers: int = 2, num_heads: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pi_in = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.val_emb = nn.Embedding(3, hidden_dim)
        self.bos_emb = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=2 * hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.causal_encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def _causal_mask(self, length: int, device: torch.device) -> Tensor:
        return torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1)

    def forward_teacher_forced(
        self,
        nodes_pi: Tensor,   # [B, P, H]
        q_ctx_pi: Tensor,   # [B, P, H]
        v0_tgt: Tensor,     # [B, P] long in {0, 1, 2}
    ) -> Tensor:
        """Parallel teacher-forced chain-rule logits ``[B, P, 3]`` with zero target leakage."""
        B, P, H = nodes_pi.shape
        pi_feat = self.pi_in(torch.cat([nodes_pi, q_ctx_pi], dim=-1))  # [B, P, H]
        hist = pi_feat.new_empty((B, P, H))
        hist[:, 0, :] = self.bos_emb
        if P > 1:
            hist[:, 1:, :] = pi_feat[:, :-1, :] + self.val_emb(v0_tgt[:, :-1].clamp(0, 2))
        ctx = self.out_norm(
            self.causal_encoder(hist, mask=self._causal_mask(P, hist.device), is_causal=True)
        )
        return self.out_head(torch.cat([pi_feat, ctx], dim=-1))

    def decode(
        self,
        nodes_pi: Tensor,   # [1, P, H]
        q_ctx_pi: Tensor,   # [1, P, H]
        *,
        temperature: float = 0.0,
    ) -> Tuple[Tensor, Tensor]:
        """Autoregressively decode ``v0`` across all ``P`` PIs, returning ``(act [P], mean_log_prob)``."""
        _, P, H = nodes_pi.shape
        device = nodes_pi.device
        pi_feat = self.pi_in(torch.cat([nodes_pi, q_ctx_pi], dim=-1))  # [1, P, H]
        hist_tokens: List[Tensor] = [self.bos_emb.view(1, 1, H)]
        chosen: List[int] = []
        lps: List[Tensor] = []
        for p in range(P):
            hist = torch.cat(hist_tokens, dim=1)  # [1, p + 1, H]
            ctx = self.out_norm(
                self.causal_encoder(hist, mask=self._causal_mask(p + 1, device), is_causal=True)
            )
            step_logits = self.out_head(torch.cat([pi_feat[:, p, :], ctx[:, -1, :]], dim=-1)).squeeze(0)  # [3]
            if temperature > 0.0:
                dist = torch.distributions.Categorical(logits=step_logits / temperature)
                act_t = dist.sample()
                lps.append(dist.log_prob(act_t))
                act_i = int(act_t.item())
            else:
                act_i = int(step_logits.argmax(dim=-1).item())
                lps.append(F.log_softmax(step_logits, dim=-1)[act_i])
            chosen.append(act_i)
            if p + 1 < P:
                nxt = (pi_feat[:, p, :] + self.val_emb.weight[act_i]).unsqueeze(1)
                hist_tokens.append(nxt)
        act = torch.tensor(chosen, dtype=torch.long, device=device)
        mean_lp = torch.stack(lps).mean() if lps else torch.zeros((), device=device)
        return act, mean_lp


class HybridProgramGenerator(nn.Module):
    """Design I1: Fault-free trunk + dynamic uncovered-fault state-refresh sweep."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        *,
        node_dim: int = 256,
        heads: int = 4,
        q_hidden: int = 384,
        q_layers: int = 4,
        num_queries: int = 16,
        ar_v0: bool = False,
        ar_v0_layers: int = 2,
        ar_v0_max_steps: int = 64,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.ar_v0 = ar_v0
        self.ar_v0_max_steps = ar_v0_max_steps
        self.trunk = FaultFreeProgramTrunk(vocab, node_dim=node_dim, heads=heads)
        self.fault_model_emb = nn.Embedding(3, node_dim)  # 0=sa, 1=tf, 2=mixed
        self.cov_proj = nn.Linear(1, node_dim)
        # 5 dynamic state channels: [uncov_sa0, uncov_sa1, uncov_t01, uncov_t10, cov_gap]
        self.state_proj = nn.Sequential(
            nn.Linear(5, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )
        self.state_fuse = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )
        self.refresh_fwd = AttentionSweep(node_dim, heads)
        self.refresh_bwd = AttentionSweep(node_dim, heads)
        self.refresh_out = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.LayerNorm(node_dim))
        self.q_former = ProgramQueryFormer(
            d_node=node_dim, hidden_dim=q_hidden, num_queries=num_queries, num_layers=q_layers
        )
        self.decoder = ProgramEntryDecoder(hidden_dim=q_hidden, num_heads=8)
        self.v0_ar_decoder: Optional[CausalPIAutoregressiveDecoder] = None
        if ar_v0:
            self.v0_ar_decoder = CausalPIAutoregressiveDecoder(
                hidden_dim=q_hidden,
                num_layers=ar_v0_layers,
                num_heads=8,
            )

    def init_from_explicit_checkpoint(self, checkpoint_path: Any) -> Dict[str, Any]:
        """Transfer pretrained explicit ``SweepEncoder`` weights into ``FaultFreeProgramTrunk``.

        Accepts checkpoints from ``train_gen_explicit`` (``ar`` / ``diffusion``) or
        ``train_retest`` (``encoder="sweep"``). Exact-shape tensors are copied directly;
        when ``attr.mlp.0.weight`` includes trailing fault/assignment context columns,
        its leading fault-free columns are sliced cleanly into the fault-free trunk.
        """
        from pathlib import Path

        payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        raw_state = payload.get("model", payload)
        enc_state = {
            k[len("encoder."):]: v
            for k, v in raw_state.items()
            if k.startswith("encoder.")
        }
        if not enc_state:
            enc_state = dict(raw_state)

        trunk_state = self.trunk.state_dict()
        updated = dict(trunk_state)
        loaded = 0
        sliced = 0
        skipped: List[str] = []

        for key, target in trunk_state.items():
            src = enc_state.get(key)
            if src is None:
                skipped.append(key)
                continue
            if src.shape == target.shape:
                updated[key] = src.to(dtype=target.dtype)
                loaded += 1
            elif (
                src.ndim == 2
                and target.ndim == 2
                and src.shape[0] == target.shape[0]
                and src.shape[1] > target.shape[1]
            ):
                # Leading columns correspond to gate attribute embeddings + structural/local
                # features, omitting trailing fault/assignment context channels.
                updated[key] = src[:, : target.shape[1]].to(dtype=target.dtype)
                sliced += 1
            else:
                skipped.append(key)

        self.trunk.load_state_dict(updated, strict=True)
        return {"loaded": loaded, "sliced": sliced, "skipped": skipped}

    def refresh_state(
        self,
        h0: Tensor,
        edge_index: Tensor,
        edge_vecs: Tensor,
        level: Tensor,
        rlevel: Tensor,
        node_state: Tensor,  # [N, 5]
    ) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        x = self.state_fuse(torch.cat([h0, self.state_proj(node_state)], dim=-1))
        fwd, _ = self.refresh_fwd(x, level, src, dst, edge_vecs)
        bwd, _ = self.refresh_bwd(fwd, rlevel, dst, src, edge_vecs)
        return h0 + self.refresh_out(torch.cat([fwd, bwd], dim=-1))

    def step_logits(
        self,
        h_k: Tensor,
        node_state: Tensor,
        *,
        fault_model_id: int = 2,
        target_cov: float = 1.0,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        device = h_k.device
        task_emb = self.fault_model_emb.weight[fault_model_id] + self.cov_proj(
            torch.tensor([target_cov], dtype=h_k.dtype, device=device)
        )
        # Pool uncovered nodes as structural seed
        uncov_w = node_state[:, :4].sum(dim=-1, keepdim=True)  # [N, 1]
        if uncov_w.sum() > 0:
            uncov_pool = (h_k * uncov_w).sum(dim=0) / uncov_w.sum().clamp(min=1.0)
        else:
            uncov_pool = h_k.mean(dim=0)
        seed_vec = (task_emb + uncov_pool).unsqueeze(0)  # [1, D]

        queries, nodes_h = self.q_former(h_k, seed_vec)
        self._last_queries = queries
        stop_logit, type_logits, v0_logits, q_ctx = self.decoder.forward_v0(queries, nodes_h)
        return stop_logit, type_logits, v0_logits, q_ctx, nodes_h

    @staticmethod
    def build_node_state(
        num_nodes: int,
        uncov: Mapping[str, Sequence[int]],
        cov_gap: float,
        device: torch.device,
    ) -> Tensor:
        s = torch.zeros((num_nodes, 5), dtype=torch.float32, device=device)
        for col, key in enumerate(("sa0", "sa1", "t01", "t10")):
            idxs = uncov.get(key) or ()
            if idxs:
                s[torch.tensor(list(idxs), dtype=torch.long, device=device), col] = 1.0
        s[:, 4] = float(cov_gap)
        return s

    def compute_supervised_loss(
        self,
        sample: ProgramCircuitSample,
        device: torch.device,
        *,
        max_steps_per_circuit: int = 20,
    ) -> Dict[str, Tensor]:
        """Stage 1 supervised NLL over canonical steps + terminal STOP (all S+1 steps batched in ONE GPU pass!)."""
        graph = sample.graph.to(device)
        n = int(graph.num_nodes)
        pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten()
        if pi_indices.numel() == 0:
            z = torch.zeros((), device=device, requires_grad=True)
            return {"loss": z, "v0": z, "v1": z, "stop": z, "type": z}

        h0, edge_vecs, level, rlevel = self.trunk(graph)
        steps = sample.entries[:max_steps_per_circuit]
        S = len(steps)
        M = S + 1  # S active steps + 1 terminal STOP step

        # Build [M, N, 5] states and replicate graph across M steps in ONE batched sweep
        states = torch.zeros((M, n, 5), dtype=torch.float32, device=device)
        for idx, st in enumerate(steps):
            cov_b = st.get("cov_before") or {"sa": 0.0, "tf": 0.0}
            gap = max(0.0, 1.0 - 0.5 * (cov_b["sa"] + cov_b["tf"]))
            states[idx] = self.build_node_state(n, st["uncovered_before"], gap, device)

        # Tile edges, levels, h0 across M steps -> 1 batched forward+backward AttentionSweep!
        offsets = (torch.arange(M, device=device) * n).view(M, 1, 1)
        batched_ei = (graph.edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1)
        batched_ev = edge_vecs.repeat(M, 1)
        batched_lvl = level.repeat(M)
        batched_rlvl = rlevel.repeat(M)
        batched_h0 = h0.repeat(M, 1)
        h_all = self.refresh_state(
            batched_h0, batched_ei, batched_ev, batched_lvl, batched_rlvl, states.reshape(M * n, 5)
        ).view(M, n, -1)

        # Batched ProgramQueryFormer over all M steps simultaneously!
        task_emb = self.fault_model_emb.weight[2] + self.cov_proj(
            torch.tensor([1.0], dtype=h_all.dtype, device=device)
        )
        uncov_w = states[:, :, :4].sum(dim=-1, keepdim=True)  # [M, N, 1]
        w_sum = uncov_w.sum(dim=1)                            # [M, 1]
        uncov_pool = torch.where(
            w_sum > 0,
            (h_all * uncov_w).sum(dim=1) / w_sum.clamp(min=1.0),
            h_all.mean(dim=1),
        )
        seed_vecs = task_emb.unsqueeze(0) + uncov_pool        # [M, D]

        nodes_h = self.q_former.node_in(h_all)                # [M, N, H]
        mask = torch.ones((M, n), dtype=torch.bool, device=device)
        q = self.q_former.query_emb.unsqueeze(0) + self.q_former.seed_proj(seed_vecs).unsqueeze(1)
        for blk in self.q_former.blocks:
            q = blk(q, graph_kv=nodes_h, graph_kv_mask=mask)
        queries = self.q_former.out_norm(q)                   # [M, Q, H]

        q_mean = queries.mean(dim=1)                          # [M, H]
        stop_logits = self.decoder.stop_head(q_mean).squeeze(-1)  # [M]
        stop_tgt = torch.zeros(M, dtype=stop_logits.dtype, device=device)
        stop_tgt[-1] = 1.0
        l_stop = F.binary_cross_entropy_with_logits(stop_logits, stop_tgt)

        type_logits = self.decoder.type_head(q_mean[:S])      # [S, 2]
        type_tgt = torch.tensor(
            [1 if (st["entry"].get("type") == "tf" and st["entry"].get("v1") is not None) else 0 for st in steps],
            dtype=torch.long,
            device=device,
        )
        l_type = F.cross_entropy(type_logits, type_tgt)

        # Batched query context & v0 logits on active steps [S, N, H]
        q_act, n_act = queries[:S], nodes_h[:S]
        scores = torch.einsum("bqh,bnh->bqn", self.decoder.ptr_q(q_act), self.decoder.ptr_k(n_act)) / math.sqrt(self.decoder.hidden_dim)
        q_ctx = torch.einsum("bqn,bqh->bnh", scores.softmax(dim=1), q_act)
        v0_logits = self.decoder.v0_head(torch.cat([n_act, q_ctx], dim=-1))  # [S, N, 3]

        v0_pi_logits = v0_logits[:, pi_indices, :]            # [S, P, 3]
        tgt_v0_all = torch.stack([
            _dict_to_pi_class(st["entry"]["v0"], graph.node_names, graph.pi_node_mask, device)
            for st in steps
        ], dim=0)                                             # [S, N]
        v0_pi_tgt = tgt_v0_all[:, pi_indices]                 # [S, P]
        if self.ar_v0 and self.v0_ar_decoder is not None:
            ar_logits = self.v0_ar_decoder.forward_teacher_forced(
                n_act[:, pi_indices, :], q_ctx[:, pi_indices, :], v0_pi_tgt
            )
            l_v0 = F.cross_entropy(ar_logits.reshape(-1, 3), v0_pi_tgt.reshape(-1))
        else:
            l_v0 = F.cross_entropy(v0_pi_logits.reshape(-1, 3), v0_pi_tgt.reshape(-1))

        # Batched v1 logits on all TF steps simultaneously!
        tf_idx = [i for i, is_tf in enumerate(type_tgt.tolist()) if is_tf == 1]
        if tf_idx:
            tf_t = torch.tensor(tf_idx, dtype=torch.long, device=device)
            pi_h = n_act[tf_t][:, pi_indices, :] + self.decoder.v0_emb(tgt_v0_all[tf_t][:, pi_indices].clamp(0, 2))
            h_in = self.decoder.v1_attn_norm(pi_h)
            h_attn, _ = self.decoder.v1_self_attn(h_in, h_in, h_in, need_weights=False)
            pi_h = pi_h + h_attn
            v1_logits = self.decoder.v1_head(torch.cat([pi_h, q_ctx[tf_t][:, pi_indices, :]], dim=-1))
            tgt_v1_tf = torch.stack([
                _dict_to_pi_class(steps[i]["entry"]["v1"], graph.node_names, graph.pi_node_mask, device)[pi_indices]
                for i in tf_idx
            ], dim=0)
            l_v1 = F.cross_entropy(v1_logits.reshape(-1, 3), tgt_v1_tf.reshape(-1))
        else:
            l_v1 = l_v0 * 0.0

        total = l_v0 + l_v1 + 0.5 * l_stop + 0.25 * l_type
        return {"loss": total, "v0": l_v0, "v1": l_v1, "stop": l_stop, "type": l_type}

    @staticmethod
    def _class_weights(targets: Tensor, logits: Tensor) -> Tensor:
        n_care = (targets != 2).sum().float()
        n_x = (targets == 2).sum().float()
        cw = (n_x / n_care.clamp(min=1.0)).clamp(min=1.0, max=6.0)
        return logits.new_tensor([cw.item(), cw.item(), 1.0])

    def rollout_episode(
        self,
        sample: ProgramCircuitSample,
        compiled: Any,
        *,
        max_steps: int = 24,
        temperature: float = 0.0,
        device: torch.device = torch.device("cpu"),
        with_grad: bool = False,
        target_cov: float = 0.999,
    ) -> Tuple[List[Dict[str, Any]], Tensor, Dict[str, Any]]:
        """Roll out one complete test program with live digital fault dropping.

        Returns ``(entries, total_log_prob, stats)``. Used for both inference
        (``temperature=0.0, with_grad=False``) and Stage 2 GRPO/GDPO RL
        (``temperature>0, with_grad=True``).
        """
        ctx_mgr = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx_mgr:
            graph = sample.graph.to(device)
            n = int(graph.num_nodes)
            pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten()
            pi_list = pi_indices.cpu().tolist()
            cand_nets = sorted(sample.parsed.net_drivers.keys())
            all_nets = set(cand_nets)
            denom = max(1, 2 * len(all_nets))

            uncov_sa0 = set(all_nets)
            uncov_sa1 = set(all_nets)
            uncov_t01 = set(all_nets)
            uncov_t10 = set(all_nets)

            h0, edge_vecs, level, rlevel = self.trunk(graph)
            entries: List[Dict[str, Any]] = []
            log_probs: List[Tensor] = []

            for step_i in range(max_steps):
                c_sa = 1.0 - (len(uncov_sa0) + len(uncov_sa1)) / denom
                c_tf = 1.0 - (len(uncov_t01) + len(uncov_t10)) / denom
                gap = max(0.0, target_cov - 0.5 * (c_sa + c_tf))
                uncov_nodes = {
                    "sa0": [sample.net_to_node[m] for m in uncov_sa0 if m in sample.net_to_node],
                    "sa1": [sample.net_to_node[m] for m in uncov_sa1 if m in sample.net_to_node],
                    "t01": [sample.net_to_node[m] for m in uncov_t01 if m in sample.net_to_node],
                    "t10": [sample.net_to_node[m] for m in uncov_t10 if m in sample.net_to_node],
                }
                node_state = self.build_node_state(n, uncov_nodes, gap, device)
                h_k = self.refresh_state(h0, graph.edge_index, edge_vecs, level, rlevel, node_state)
                stop_logit, type_logits, v0_logits, q_ctx, nodes_h = self.step_logits(
                    h_k, node_state, target_cov=target_cov
                )

                stop_prob = torch.sigmoid(stop_logit)
                if step_i > 0 and (gap <= 1e-4):
                    break
                if temperature > 0.0:
                    stop_act = torch.bernoulli(stop_prob).item() if step_i > 0 else 0.0
                else:
                    stop_act = 1.0 if (step_i > 0 and stop_prob.item() >= 0.5) else 0.0
                lp_stop = -F.binary_cross_entropy_with_logits(
                    stop_logit, torch.tensor([stop_act], dtype=stop_logit.dtype, device=device)
                )
                log_probs.append(lp_stop)
                if stop_act > 0.5:
                    break

                # Always favor transition pairs when TF faults remain, otherwise sample type
                if temperature > 0.0:
                    t_dist = torch.distributions.Categorical(logits=type_logits / temperature)
                    t_act = t_dist.sample()
                    log_probs.append(t_dist.log_prob(t_act).squeeze(0))
                    is_tf = int(t_act.item())
                else:
                    is_tf = int(type_logits.argmax(dim=-1).item())
                    log_probs.append(F.log_softmax(type_logits, dim=-1)[0, is_tf])

                # Sample/decode v0 on PI nodes (conditioned joint AR when ar_v0=True)
                v0_full = torch.full((n,), 2, dtype=torch.long, device=device)
                if self.ar_v0 and self.v0_ar_decoder is not None:
                    act0, lp0 = self.v0_ar_decoder.decode(
                        nodes_h[:, pi_indices, :], q_ctx[:, pi_indices, :], temperature=temperature
                    )
                    log_probs.append(lp0)
                    v0_full[pi_indices] = act0
                else:
                    v0_pi_logits = v0_logits[0, pi_indices]  # [P, 3]
                    if temperature > 0.0:
                        d0 = torch.distributions.Categorical(logits=v0_pi_logits / temperature)
                        act0 = d0.sample()
                        log_probs.append(d0.log_prob(act0).mean())
                    else:
                        act0 = v0_pi_logits.argmax(dim=-1)
                        log_probs.append(F.log_softmax(v0_pi_logits, dim=-1).gather(1, act0.unsqueeze(-1)).mean())
                    v0_full[pi_indices] = act0
                v0_dict = _pi_class_to_dict(v0_full, graph.node_names, pi_list, sample.inputs)

                v1_dict = None
                if is_tf:
                    v1_pi_logits = self.decoder.forward_v1(nodes_h, q_ctx, v0_full, pi_indices)
                    if temperature > 0.0:
                        d1 = torch.distributions.Categorical(logits=v1_pi_logits / temperature)
                        act1 = d1.sample()
                        log_probs.append(d1.log_prob(act1).mean())
                    else:
                        act1 = v1_pi_logits.argmax(dim=-1)
                        log_probs.append(F.log_softmax(v1_pi_logits, dim=-1).gather(1, act1.unsqueeze(-1)).mean())
                    v1_full = torch.full((n,), 2, dtype=torch.long, device=device)
                    v1_full[pi_indices] = act1
                    v1_dict = _pi_class_to_dict(v1_full, graph.node_names, pi_list, sample.inputs)

                entry = {"type": "tf" if is_tf else "sa", "v0": v0_dict, "v1": v1_dict}
                entries.append(entry)

                # Live digital fault dropping
                det = fast_detect_pair_sa_tf(compiled, cand_nets, sample.outputs, v0_dict, v1_dict)
                uncov_sa0 -= det["sa0"]
                uncov_sa1 -= det["sa1"]
                uncov_t01 -= det["t01"]
                uncov_t10 -= det["t10"]

            total_lp = torch.stack(log_probs).sum() if log_probs else torch.zeros((), device=device)
            stats = {
                "c_sa": 1.0 - (len(uncov_sa0) + len(uncov_sa1)) / denom,
                "c_tf": 1.0 - (len(uncov_t01) + len(uncov_t10)) / denom,
                "entries": len(entries),
            }
            return entries, total_lp, stats

    @torch.no_grad()
    def generate_program(
        self,
        sample: ProgramCircuitSample,
        compiled: Any,
        *,
        max_steps: int = 24,
        device: torch.device = torch.device("cpu"),
        temperature: float = 0.75,
        target_cov: float = 0.999,
    ) -> List[Dict[str, Any]]:
        """Generate a compact program with live digital fault dropping.

        Uses greedy decoding whenever the fault state advances, switches to
        temperature sampling if a greedy draw yields zero new fault drops
        (preventing deterministic fixed-point loops), and prunes zero-gain
        candidates on the fly.
        """
        self.eval()
        graph = sample.graph.to(device)
        n = int(graph.num_nodes)
        pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten()
        pi_list = pi_indices.cpu().tolist()
        cand_nets = sorted(sample.parsed.net_drivers.keys())
        all_nets = set(cand_nets)
        denom = max(1, 2 * len(all_nets))

        uncov_sa0 = set(all_nets)
        uncov_sa1 = set(all_nets)
        uncov_t01 = set(all_nets)
        uncov_t10 = set(all_nets)

        h0, edge_vecs, level, rlevel = self.trunk(graph)
        entries: List[Dict[str, Any]] = []
        consecutive_misses = 0
        cached_step = None

        while len(entries) < max_steps:
            c_sa = 1.0 - (len(uncov_sa0) + len(uncov_sa1)) / denom
            c_tf = 1.0 - (len(uncov_t01) + len(uncov_t10)) / denom
            gap = max(0.0, target_cov - 0.5 * (c_sa + c_tf))
            if len(entries) > 0 and gap <= 1e-4:
                break

            if cached_step is None:
                uncov_nodes = {
                    "sa0": [sample.net_to_node[m] for m in uncov_sa0 if m in sample.net_to_node],
                    "sa1": [sample.net_to_node[m] for m in uncov_sa1 if m in sample.net_to_node],
                    "t01": [sample.net_to_node[m] for m in uncov_t01 if m in sample.net_to_node],
                    "t10": [sample.net_to_node[m] for m in uncov_t10 if m in sample.net_to_node],
                }
                node_state = self.build_node_state(n, uncov_nodes, gap, device)
                h_k = self.refresh_state(h0, graph.edge_index, edge_vecs, level, rlevel, node_state)
                cached_step = self.step_logits(h_k, node_state, target_cov=target_cov)

            stop_logit, type_logits, v0_logits, q_ctx, nodes_h = cached_step
            use_sample = consecutive_misses > 0
            tau = max(0.1, float(temperature))

            if self.ar_v0 and self.v0_ar_decoder is not None:
                act0, _ = self.v0_ar_decoder.decode(
                    nodes_h[:, pi_indices, :], q_ctx[:, pi_indices, :], temperature=tau if use_sample else 0.0
                )
            else:
                v0_pi_logits = v0_logits[0, pi_indices]
                if use_sample:
                    act0 = torch.distributions.Categorical(logits=v0_pi_logits / tau).sample()
                else:
                    act0 = v0_pi_logits.argmax(dim=-1)
            v0_full = torch.full((n,), 2, dtype=torch.long, device=device)
            v0_full[pi_indices] = act0
            v0_dict = _pi_class_to_dict(v0_full, graph.node_names, pi_list, sample.inputs)

            # Prefer transition pair whenever transition faults remain uncovered
            need_tf = bool(uncov_t01 or uncov_t10)
            is_tf = 1 if (need_tf or int(type_logits.argmax(dim=-1).item()) == 1) else 0
            v1_dict = None
            if is_tf:
                v1_pi_logits = self.decoder.forward_v1(nodes_h, q_ctx, v0_full, pi_indices)
                if use_sample:
                    act1 = torch.distributions.Categorical(logits=v1_pi_logits / tau).sample()
                else:
                    act1 = v1_pi_logits.argmax(dim=-1)
                v1_full = torch.full((n,), 2, dtype=torch.long, device=device)
                v1_full[pi_indices] = act1
                v1_dict = _pi_class_to_dict(v1_full, graph.node_names, pi_list, sample.inputs)

            det = fast_detect_pair_sa_tf(compiled, cand_nets, sample.outputs, v0_dict, v1_dict)
            gain = (
                len(det["sa0"] & uncov_sa0)
                + len(det["sa1"] & uncov_sa1)
                + len(det["t01"] & uncov_t01)
                + len(det["t10"] & uncov_t10)
            )
            if gain > 0:
                uncov_sa0 -= det["sa0"]
                uncov_sa1 -= det["sa1"]
                uncov_t01 -= det["t01"]
                uncov_t10 -= det["t10"]
                entries.append({"type": "tf" if is_tf else "sa", "v0": v0_dict, "v1": v1_dict})
                consecutive_misses = 0
                cached_step = None
            else:
                consecutive_misses += 1
                if consecutive_misses >= 6:
                    break

        if not entries:
            entries.append({"type": "tf", "v0": {k: 0 for k in sample.inputs}, "v1": {k: 1 for k in sample.inputs}})
        return entries


def load_hybrid_checkpoint(checkpoint: str, device: torch.device) -> Tuple[HybridProgramGenerator, GateAttributeVocab]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = GateAttributeVocab.from_dict(payload["vocab"])
    a = payload["args"]
    model = HybridProgramGenerator(
        vocab,
        node_dim=a.get("node_dim", 256),
        heads=a.get("sweep_heads", 4),
        q_hidden=a.get("q_hidden", 384),
        q_layers=a.get("q_layers", 4),
        num_queries=a.get("num_queries", 16),
        ar_v0=bool(a.get("ar_v0", False)),
    )
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), vocab
