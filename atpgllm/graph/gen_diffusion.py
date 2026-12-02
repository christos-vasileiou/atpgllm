"""Track 1, Design E1: Assignment-Aware Masked Diffusion / Iterative Re-Sweep.

Converts Model A (``SweepEncoder`` + ``RoleQueryFormer``) into a joint generative
model by adding 3 node-level assignment channels ``(assign_0, assign_1, assign_x)``
(``context_dim: 5 -> 8``) and replacing the independent binary care/value heads
with a 3-class categorical head ``{0, 1, x}`` trained via masked denoising CE on
individual detecting patterns.

Optional ``prop_cond=True`` (**E1-Prop**) propagates currently committed PI bits
through the compiled 3-valued Good Machine (``propagate_3valued``) before each
sweep step so internal gates carry their implied ``(0, 1, x)`` logic state.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from atpgllm.graph.fault_context import NUM_FAULT_FEATURES
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import node_values_from_machine, propagate_3valued
from atpgllm.graph.netlist_parser import NUM_STRUCTURAL_FEATURES
from atpgllm.graph.node_encoder import AttributeDecompositionEncoder
from atpgllm.graph.retest_qformer import RoleQueryFormer, anti_collapse, soft_pointer_bce
from atpgllm.graph.size.trunk import NUM_LOCAL_FEATURES
from atpgllm.graph.sweep_encoder import SweepEncoder, fanout_cone

NUM_ASSIGN_CHANNELS = 3  # (assign_0, assign_1, assign_x)


class AssignmentSweepEncoder(SweepEncoder):
    """``SweepEncoder`` extended with 3 PI/gate assignment channels (``context_dim = 8``)."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        node_dim: int = 256,
        heads: int = 4,
        rounds: int = 1,
        dual: bool = False,
        per_attr_dim: int = 16,
        attr_hidden: int = 128,
        local_features: bool = False,
    ) -> None:
        super().__init__(
            vocab,
            node_dim=node_dim,
            heads=heads,
            rounds=rounds,
            dual=dual,
            per_attr_dim=per_attr_dim,
            attr_hidden=attr_hidden,
            local_features=local_features,
        )
        # Replace attribute encoder with context_dim = 5 fault + 3 assignment = 8
        self.attr = AttributeDecompositionEncoder.from_vocab(
            vocab,
            per_attr_dim=per_attr_dim,
            structural_dim=NUM_LOCAL_FEATURES if local_features else NUM_STRUCTURAL_FEATURES,
            context_dim=NUM_FAULT_FEATURES + NUM_ASSIGN_CHANNELS,
            hidden_dim=attr_hidden,
            out_dim=node_dim,
        )

    def forward(self, data: Any, assign_feats: Optional[Tensor] = None) -> Dict[str, Tensor]:
        level, rlevel = self.levels(data)
        src, dst = data.edge_index[0], data.edge_index[1]
        fault_feats = getattr(data, "fault_feats", None)
        n = data.gate_attrs.size(0)
        device = data.gate_attrs.device
        if fault_feats is None:
            fault_feats = torch.zeros((n, NUM_FAULT_FEATURES), dtype=torch.float32, device=device)
        if assign_feats is None:
            assign_feats = getattr(data, "assign_feats", None)
        if assign_feats is None:
            assign_feats = torch.zeros((n, NUM_ASSIGN_CHANNELS), dtype=fault_feats.dtype, device=device)

        assign_f = assign_feats.to(device=device, dtype=fault_feats.dtype)
        feats = self.node_features(data, level, rlevel)
        if self.dual:
            fault_edge = getattr(data, "fault_edge", None)
            if fault_edge is None:
                fault_edge = fault_feats.new_zeros(src.numel())
            ctx_good = torch.cat([torch.zeros_like(fault_feats), assign_f], dim=-1)
            ctx_faulty = torch.cat([fault_feats, assign_f], dim=-1)
            x_good = self.attr(data.gate_attrs, feats, ctx_good)
            x_faulty = self.attr(data.gate_attrs, feats, ctx_faulty)
            good, _ = self.fwd(x_good, level, src, dst, self.edge_vectors(data, with_fault=False))
            e = self.edge_vectors(data)
            on_fault_net = fault_edge > 0.5
            stuck = self.stuck_emb((fault_feats[src, 4] > 0.5).long())
            faulty, a_fwd = self.fwd(
                x_faulty, level, src, dst, e, source_override=stuck, override_mask=on_fault_net
            )
            cone = fanout_cone(data.edge_index, good.size(0), dst[on_fault_net])
            faulty = torch.where(cone.unsqueeze(-1), faulty, good)
            discrepancy = faulty - good
            start = self.mix(torch.cat([good, faulty, discrepancy], dim=-1))
            bwd, a_bwd = self.bwd(start, rlevel, dst, src, e)
            self.last_attention = {"fwd": a_fwd.detach(), "bwd": a_bwd.detach()}
            return {
                "node_embs": self.out(torch.cat([faulty, bwd], dim=-1)),
                "fwd": faulty,
                "bwd": bwd,
                "fwd_good": good,
                "fwd_faulty": faulty,
                "discrepancy": discrepancy,
            }

        ctx = torch.cat([fault_feats, assign_f], dim=-1)
        x = self.attr(data.gate_attrs, feats, ctx)
        e = self.edge_vectors(data)
        for _ in range(self.rounds):
            fwd, a_fwd = self.fwd(x, level, src, dst, e)
            bwd, a_bwd = self.bwd(fwd, rlevel, dst, src, e)
            x = self.out(torch.cat([fwd, bwd], dim=-1))
        self.last_attention = {"fwd": a_fwd.detach(), "bwd": a_bwd.detach()}
        return {"node_embs": x, "fwd": fwd, "bwd": bwd}


def _dense(batch: Batch, name: str, dtype=None) -> Tensor:
    val, _ = to_dense_batch(getattr(batch, name), batch.batch)
    return val if dtype is None else val.to(dtype)


def sample_diffusion_mask(
    batch: Batch,
    *,
    empty_prob: float = 0.20,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """Sample masked PI nodes and build ``assign_feats [N_total, 3]``.

    Returns
    -------
    masked_pi : Tensor[N_total] (bool)
        True on PI nodes that are masked (supervised by denoising CE).
    assign_feats : Tensor[N_total, 3] (float)
        One-hot ``(0, 1, x)`` on *revealed* PI nodes, ``[0, 0, 0]`` on masked PIs
        and non-PI nodes.
    """
    device = batch.pi_node_mask.device
    n_total = batch.pi_node_mask.size(0)
    pi_mask = batch.pi_node_mask.bool()
    pattern_cls = batch.pattern_class.long()
    b_idx = batch.batch
    num_graphs = int(batch.num_graphs)

    masked_pi = torch.zeros(n_total, dtype=torch.bool, device=device)
    assign_feats = torch.zeros((n_total, 3), dtype=torch.float32, device=device)

    for g in range(num_graphs):
        pis = torch.nonzero((b_idx == g) & pi_mask, as_tuple=False).flatten()
        n_pi = pis.numel()
        if n_pi == 0:
            continue
        u_empty = torch.rand(1, device=device, generator=generator).item()
        if u_empty < empty_prob:
            k_mask = n_pi
        else:
            r = torch.rand(1, device=device, generator=generator).item()
            k_mask = max(1, min(n_pi, int(math.ceil(r * n_pi))))
        perm = torch.randperm(n_pi, device=device, generator=generator)
        m_nodes = pis[perm[:k_mask]]
        r_nodes = pis[perm[k_mask:]]
        masked_pi[m_nodes] = True
        if r_nodes.numel() > 0:
            cls_r = pattern_cls[r_nodes].clamp(0, 2)
            assign_feats[r_nodes] = F.one_hot(cls_r, num_classes=3).float()

    return masked_pi, assign_feats


def attach_prop_conditioning(
    graphs: Sequence[Data],
    masked_pi: Tensor,
    assign_feats: Tensor,
    batch_idx: Tensor,
    compiled_lookup: Mapping[str, Any],
    parsed_lookup: Mapping[str, Any],
) -> Tensor:
    """E1-Prop: fill internal gates' 3 channels with exact 3-valued Good Machine propagation."""
    out = assign_feats.clone()
    offset = 0
    for g_i, g in enumerate(graphs):
        n = int(g.num_nodes)
        key = getattr(g, "netlist_key", None)
        if key is not None and key in compiled_lookup and key in parsed_lookup:
            pi_mask = g.pi_node_mask.bool().cpu().tolist()
            loc_masked = masked_pi[offset : offset + n].cpu().tolist()
            loc_cls = g.pattern_class.cpu().tolist()
            vec: Dict[str, Any] = {}
            for i, name in enumerate(g.node_names):
                if not pi_mask[i]:
                    continue
                if loc_masked[i] or loc_cls[i] == 2:
                    vec[name] = "x"
                else:
                    vec[name] = int(loc_cls[i])
            gm = propagate_3valued(compiled_lookup[key], vec)
            prop = node_values_from_machine(parsed_lookup[key], gm).to(out.device)
            # Keep masked PIs as [0, 0, 0] and revealed PIs as their exact 3-class assignment
            non_pi = ~g.pi_node_mask.bool().to(out.device)
            out[offset : offset + n][non_pi] = prop[non_pi]
        offset += n
    return out


class MaskedDiffusionATPG(nn.Module):
    """Design E1 / E1-Prop: Assignment-aware iterative masked diffusion ATPG model."""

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
        local_features: bool = False,
        prop_cond: bool = False,
        dual: bool = False,
    ) -> None:
        super().__init__()
        self.prop_cond = prop_cond
        self.encoder = AssignmentSweepEncoder(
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
        # 3-class categorical head {0, 1, x} per node via care queries + LayerNorm
        self.tri_head = nn.Sequential(
            nn.Linear(2 * q_hidden, q_hidden),
            nn.LayerNorm(q_hidden),
            nn.GELU(),
            nn.Linear(q_hidden, 3),
        )

    def forward(self, batch: Batch, assign_feats: Optional[Tensor] = None) -> Dict[str, Tensor]:
        enc = self.encoder(batch, assign_feats=assign_feats)
        queries = self.q_former(enc["node_embs"], batch.batch, batch.fault_feats)
        nodes = self.q_former.last["nodes"]         # [B, N_max, H]
        node_mask = self.q_former.last["node_mask"]  # [B, N_max]

        scores = self.q_former.pointer_scores("care", queries, nodes)  # [B, S, N_max]
        attn = scores.softmax(dim=1)
        care_ctx = torch.einsum("bsn,bsh->bnh", attn, queries[:, self.q_former.role_slice("care")])
        tri_logits = self.tri_head(torch.cat([nodes, care_ctx], dim=-1))  # [B, N_max, 3]
        return {
            "enc": enc,
            "queries": queries,
            "nodes": nodes,
            "node_mask": node_mask,
            "tri_logits": tri_logits,
        }

    def compute_losses(
        self,
        batch: Batch,
        *,
        masked_pi: Optional[Tensor] = None,
        assign_feats: Optional[Tensor] = None,
        empty_prob: float = 0.20,
    ) -> Dict[str, Tensor]:
        if masked_pi is None or assign_feats is None:
            masked_pi, assign_feats = sample_diffusion_mask(batch, empty_prob=empty_prob)

        out = self.forward(batch, assign_feats=assign_feats)
        enc = out["enc"]
        queries = out["queries"]
        nodes = out["nodes"]
        node_mask = out["node_mask"]
        tri_logits = out["tri_logits"]  # [B, N_max, 3]

        # Exact calibrated denoising NLL ONLY on masked PI nodes (no class-weight distortion!)
        dense_masked, _ = to_dense_batch(masked_pi, batch.batch, fill_value=False)
        dense_target, _ = to_dense_batch(batch.pattern_class.long(), batch.batch, fill_value=2)
        valid = dense_masked & node_mask

        if valid.any():
            logits_m = tri_logits[valid]          # [M, 3]
            targets_m = dense_target[valid]       # [M]
            loss_denoise = F.cross_entropy(logits_m, targets_m)
        else:
            loss_denoise = tri_logits.sum() * 0.0

        # Auxiliary supervision (care pointer for sharp care queries, sp, path, obs, anti_collapse)
        loss_care_aux = soft_pointer_bce(
            self.q_former.pointer_logits("care", queries, nodes),
            _dense(batch, "pattern_care").float(),
            _dense(batch, "pi_node_mask").bool() & node_mask,
        )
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
            "denoise": loss_denoise,
            "care_aux": loss_care_aux,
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
        steps: int = 4,
        temperature: float = 0.8,
        device: torch.device = torch.device("cpu"),
        compiled: Optional[Any] = None,
        parsed: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Iterative ``K``-step parallel unmasking producing ``num_samples`` joint test vectors.

        - Sample 0 is **greedy** (for ``pass@1``).
        - Samples 1..num_samples-1 use temperature + Gumbel unmasking noise for multi-mode diversity.
        """
        self.eval()
        steps = max(1, int(steps))
        n = int(graph.num_nodes)
        pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten().tolist()
        n_pi = len(pi_indices)
        if n_pi == 0:
            return [{name: "x" for name in inputs} for _ in range(num_samples)]

        batch = Batch.from_data_list([graph] * num_samples).to(device)
        # Committed state per trajectory: -1 = masked, 0 = bit 0, 1 = bit 1, 2 = explicit x
        committed = torch.full((num_samples, n), -1, dtype=torch.long, device=device)
        is_pi = torch.zeros(n, dtype=torch.bool, device=device)
        is_pi[pi_indices] = True
        pi_tensor = torch.tensor(pi_indices, dtype=torch.long, device=device)

        per_step = max(1, int(math.ceil(n_pi / steps)))

        for step_idx in range(steps):
            # Build assign_feats [num_samples * n, 3]
            assign = torch.zeros((num_samples, n, 3), dtype=torch.float32, device=device)
            rev_mask = committed >= 0
            if rev_mask.any():
                assign[rev_mask] = F.one_hot(committed[rev_mask].clamp(0, 2), num_classes=3).float()

            if self.prop_cond and compiled is not None and parsed is not None and step_idx > 0:
                names = list(graph.node_names)
                non_pi = ~is_pi
                for s_i in range(num_samples):
                    vec = {}
                    for p in pi_indices:
                        c = int(committed[s_i, p].item())
                        vec[names[p]] = c if c in (0, 1) else "x"
                    gm = propagate_3valued(compiled, vec)
                    prop = node_values_from_machine(parsed, gm).to(device)
                    assign[s_i, non_pi] = prop[non_pi]

            out = self.forward(batch, assign_feats=assign.reshape(num_samples * n, 3))
            logits = out["tri_logits"][:, :n, :]  # [num_samples, n, 3]

            # Trajectory 0: greedy; Trajectories 1..B-1: temperature sampling
            probs_greedy = F.softmax(logits[0], dim=-1)  # [n, 3]
            if num_samples > 1:
                tau = max(1e-3, float(temperature))
                probs_samp = F.softmax(logits[1:] / tau, dim=-1)  # [B-1, n, 3]

            is_last = step_idx == steps - 1
            for s_i in range(num_samples):
                still = pi_tensor[committed[s_i, pi_tensor] < 0]
                if still.numel() == 0:
                    continue
                k = still.numel() if is_last else min(still.numel(), per_step)
                if s_i == 0:
                    p_still = probs_greedy[still]           # [M, 3]
                    # Hierarchical Bayes decision: decide care (p0+p1 >= 0.5) first, then bit (p1 >= p0)
                    p_care = p_still[:, 0] + p_still[:, 1]
                    bit_pred = (p_still[:, 1] >= p_still[:, 0]).long()
                    pred = torch.where(p_care >= 0.5, bit_pred, torch.full_like(bit_pred, 2))
                    conf = torch.where(p_care >= 0.5, torch.maximum(p_still[:, 0], p_still[:, 1]), p_still[:, 2])
                    # Prioritize confident care decisions early so later steps condition on them
                    score = conf + 0.25 * p_care
                    top_idx = score.topk(k).indices
                    chosen_nodes = still[top_idx]
                    committed[s_i, chosen_nodes] = pred[top_idx]
                else:
                    p_still = probs_samp[s_i - 1, still]    # [M, 3]
                    sampled_cls = torch.multinomial(p_still, num_samples=1).squeeze(-1)
                    conf = p_still.gather(1, sampled_cls.unsqueeze(-1)).squeeze(-1)
                    # Gumbel noise diversifies unmasking order across parallel trajectories
                    u = torch.rand_like(conf).clamp(1e-6, 1.0 - 1e-6)
                    gumbel = -torch.log(-torch.log(u))
                    score = torch.log(conf.clamp(min=1e-6)) + 0.5 * gumbel
                    top_idx = score.topk(k).indices
                    chosen_nodes = still[top_idx]
                    committed[s_i, chosen_nodes] = sampled_cls[top_idx]

        # Convert committed tensors to vector dicts
        names = list(graph.node_names)
        name_to_node = {names[p]: p for p in pi_indices}
        committed_cpu = committed.cpu().tolist()
        vectors: List[Dict[str, Any]] = []
        for s_i in range(num_samples):
            vec: Dict[str, Any] = {}
            for name in inputs:
                idx = name_to_node.get(name)
                if idx is None:
                    vec[name] = "x"
                else:
                    c = committed_cpu[s_i][idx]
                    vec[name] = c if c in (0, 1) else "x"
            vectors.append(vec)
        return vectors


def build_diffusion_from_args(vocab: GateAttributeVocab, args: Any) -> MaskedDiffusionATPG:
    a = args if isinstance(args, dict) else vars(args)
    return MaskedDiffusionATPG(
        vocab,
        node_dim=a.get("node_dim", 256),
        sweep_heads=a.get("sweep_heads", 4),
        sweep_rounds=a.get("sweep_rounds", 1),
        q_hidden=a.get("q_hidden", 512),
        q_layers=a.get("q_layers", 6),
        slots=a.get("slots", 4),
        local_features=a.get("local_features", False),
        prop_cond=a.get("prop_cond", False),
        dual=a.get("dual", False),
    )
