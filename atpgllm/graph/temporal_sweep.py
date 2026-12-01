"""Extension E-Seq: Multi-Cycle Temporal Sweep Encoder & T0->T1 Transition Pair Generator.

Uses the flop tables ``state_inputs`` (QN), ``state_outputs`` (D), and ``state_inverted``
already recorded by ``netlist_parser.py`` (or pure combinational 2-cycle unrolling for
launch-off-capture T0->T1 transition faults in ``dataset-test-program-v1``):

1. Forward sweep on cycle ``t=0``.
2. Learned ``flop_bridge`` MLP (conditioned on ``state_inverted``) transfers each
   flop's ``D`` embedding at ``t=0`` into its corresponding ``QN`` embedding at ``t=1``
   (and for combinational T0->T1 transition pairs, a learned cross-cycle persistence
   residual connects every net at ``t=0`` to the same net at ``t=1``).
3. Backward sweep from ``t=1`` back through the bridge to ``t=0``.
4. Jointly decodes ``(v0, v1)`` with a 3-class masked diffusion head (or AR head)
   over both cycle frames ``[0, 1]``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from atpgllm.graph.fault_context import NUM_FAULT_FEATURES
from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_diffusion import AssignmentSweepEncoder, NUM_ASSIGN_CHANNELS
from atpgllm.graph.retest_qformer import RoleQueryFormer


class FlopTemporalBridge(nn.Module):
    """Cross-cycle D -> QN bridge conditioned on ``state_inverted`` (plus backward adjoint)."""

    def __init__(self, node_dim: int = 256) -> None:
        super().__init__()
        self.inv_emb = nn.Embedding(2, node_dim)
        self.fwd_bridge = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
            nn.Linear(node_dim, node_dim),
        )
        self.bwd_bridge = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
            nn.Linear(node_dim, node_dim),
        )
        # Combinational T0 -> T1 cross-cycle state persistence (for transition faults)
        self.net_fwd = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )
        self.net_bwd = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )

    def forward_transfer(
        self,
        h_prev: Tensor,                       # [N, D]
        state_outputs: Optional[Tensor],      # [F] D node indices
        state_inputs: Optional[Tensor],       # [F] QN node indices
        state_inverted: Optional[Tensor],     # [F] bool/long
    ) -> Tensor:
        delta = 0.25 * self.net_fwd(h_prev)
        if state_outputs is not None and state_inputs is not None and state_outputs.numel() > 0:
            inv = (
                state_inverted.long().clamp(0, 1)
                if state_inverted is not None
                else torch.zeros_like(state_outputs)
            )
            msg = self.fwd_bridge(torch.cat([h_prev[state_outputs], self.inv_emb(inv)], dim=-1))
            delta = delta.clone()
            delta.index_add_(0, state_inputs, msg)
        return delta

    def backward_transfer(
        self,
        h_next: Tensor,
        state_outputs: Optional[Tensor],
        state_inputs: Optional[Tensor],
        state_inverted: Optional[Tensor],
    ) -> Tensor:
        delta = 0.25 * self.net_bwd(h_next)
        if state_outputs is not None and state_inputs is not None and state_outputs.numel() > 0:
            inv = (
                state_inverted.long().clamp(0, 1)
                if state_inverted is not None
                else torch.zeros_like(state_outputs)
            )
            msg = self.bwd_bridge(torch.cat([h_next[state_inputs], self.inv_emb(inv)], dim=-1))
            delta = delta.clone()
            delta.index_add_(0, state_outputs, msg)
        return delta


class TemporalSweepEncoder(nn.Module):
    """Unrolls ``AssignmentSweepEncoder`` across ``T`` clock cycles (default ``T=2`` for T0->T1)."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        *,
        node_dim: int = 256,
        heads: int = 4,
        max_cycles: int = 4,
        local_features: bool = False,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.base = AssignmentSweepEncoder(
            vocab, node_dim=node_dim, heads=heads, rounds=1, local_features=local_features
        )
        self.cycle_emb = nn.Embedding(max_cycles, node_dim)
        self.bridge = FlopTemporalBridge(node_dim=node_dim)
        self.fuse = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.LayerNorm(node_dim),
        )

    def forward(
        self,
        data: Any,
        assign_per_cycle: Sequence[Tensor],  # list of T tensors, each [N, 3]
        *,
        fault_cycle: int = -1,
    ) -> List[Tensor]:
        """Return list of ``T`` per-node embeddings, each ``[N, node_dim]``."""
        T = len(assign_per_cycle)
        if fault_cycle < 0:
            fault_cycle = T - 1

        level, rlevel = self.base.levels(data)
        src, dst = data.edge_index[0], data.edge_index[1]
        feats = self.base.node_features(data, level, rlevel)
        n = data.gate_attrs.size(0)
        device = data.gate_attrs.device

        fault_feats = getattr(data, "fault_feats", None)
        if fault_feats is None:
            fault_feats = torch.zeros((n, NUM_FAULT_FEATURES), dtype=torch.float32, device=device)
        zero_fault = torch.zeros_like(fault_feats)

        s_out = getattr(data, "state_out_idx", None)
        s_in = getattr(data, "state_in_idx", None)
        s_inv = getattr(data, "state_inv_flag", None)

        # Forward pass across cycles t = 0 .. T-1
        fwd_states: List[Tensor] = []
        edge_list: List[Tensor] = []
        for t in range(T):
            ff = fault_feats if t == fault_cycle else zero_fault
            ctx = torch.cat([ff, assign_per_cycle[t].to(ff.dtype)], dim=-1)
            x_t = self.base.attr(data.gate_attrs, feats, ctx) + self.cycle_emb.weight[t]
            if t > 0:
                x_t = x_t + self.bridge.forward_transfer(fwd_states[t - 1], s_out, s_in, s_inv)
            e_t = self.base.edge_vectors(data, with_fault=(t == fault_cycle))
            edge_list.append(e_t)
            h_f, _ = self.base.fwd(x_t, level, src, dst, e_t)
            fwd_states.append(h_f)

        # Backward pass across cycles t = T-1 .. 0
        bwd_states: List[Optional[Tensor]] = [None] * T
        for t in range(T - 1, -1, -1):
            start_t = fwd_states[t]
            if t < T - 1:
                next_bwd = bwd_states[t + 1]
                assert next_bwd is not None
                start_t = start_t + self.bridge.backward_transfer(next_bwd, s_out, s_in, s_inv)
            h_b, _ = self.base.bwd(start_t, rlevel, dst, src, edge_list[t])
            bwd_states[t] = h_b

        return [self.fuse(torch.cat([fwd_states[t], bwd_states[t]], dim=-1)) for t in range(T)]


class TransitionPairGenerator(nn.Module):
    """E-Seq T=2 Masked-Diffusion Transition-Pair Generator (``(v0, v1)`` jointly)."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        *,
        node_dim: int = 256,
        heads: int = 4,
        q_hidden: int = 512,
        q_layers: int = 4,
        slots: int = 4,
        local_features: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = TemporalSweepEncoder(
            vocab, node_dim=node_dim, heads=heads, max_cycles=4, local_features=local_features
        )
        self.q_former = RoleQueryFormer(
            d_node=node_dim, hidden_dim=q_hidden, slots_per_role=slots, num_layers=q_layers
        )
        self.tri_t0 = nn.Sequential(
            nn.Linear(2 * q_hidden, q_hidden),
            nn.LayerNorm(q_hidden),
            nn.GELU(),
            nn.Linear(q_hidden, 3),
        )
        self.tri_t1 = nn.Sequential(
            nn.Linear(2 * q_hidden, q_hidden),
            nn.LayerNorm(q_hidden),
            nn.GELU(),
            nn.Linear(q_hidden, 3),
        )

    def forward(
        self,
        batch: Batch,
        assign_t0: Tensor,  # [N, 3]
        assign_t1: Tensor,  # [N, 3]
    ) -> Tuple[Tensor, Tensor]:
        h_t0, h_t1 = self.encoder(batch, [assign_t0, assign_t1], fault_cycle=1)
        # Run Q-Former on T1 embeddings (where fault is launched/observed) and read both frames
        q1 = self.q_former(h_t1, batch.batch, batch.fault_feats)
        nodes_t1 = self.q_former.last["nodes"]
        nodes_t0_h = self.q_former.graph_in_norm(self.q_former.graph_in_proj(h_t0))
        nodes_t0, _ = to_dense_batch(nodes_t0_h, batch.batch)

        scores_t1 = self.q_former.pointer_scores("care", q1, nodes_t1)
        ctx_t1 = torch.einsum("bsn,bsh->bnh", scores_t1.softmax(dim=1), q1[:, self.q_former.role_slice("care")])
        scores_t0 = self.q_former.pointer_scores("care", q1, nodes_t0)
        ctx_t0 = torch.einsum("bsn,bsh->bnh", scores_t0.softmax(dim=1), q1[:, self.q_former.role_slice("care")])

        logits_t0 = self.tri_t0(torch.cat([nodes_t0, ctx_t0], dim=-1))  # [B, N_max, 3]
        logits_t1 = self.tri_t1(torch.cat([nodes_t1, ctx_t1], dim=-1))  # [B, N_max, 3]
        return logits_t0, logits_t1

    def compute_loss(
        self,
        batch: Batch,
        target_t0: Tensor,  # [N] long in {0, 1, 2}
        target_t1: Tensor,  # [N] long in {0, 1, 2}
        empty_prob: float = 0.25,
    ) -> Dict[str, Tensor]:
        device = batch.pi_node_mask.device
        n = batch.pi_node_mask.size(0)
        pi_mask = batch.pi_node_mask.bool()
        mask0 = torch.zeros(n, dtype=torch.bool, device=device)
        mask1 = torch.zeros(n, dtype=torch.bool, device=device)
        assign0 = torch.zeros((n, 3), dtype=torch.float32, device=device)
        assign1 = torch.zeros((n, 3), dtype=torch.float32, device=device)

        for g in range(int(batch.num_graphs)):
            pis = torch.nonzero((batch.batch == g) & pi_mask, as_tuple=False).flatten()
            n_pi = pis.numel()
            if n_pi == 0:
                continue
            for m_t, a_t, tgt in ((mask0, assign0, target_t0), (mask1, assign1, target_t1)):
                r = 1.0 if torch.rand(1, device=device).item() < empty_prob else torch.rand(1, device=device).item()
                k = max(1, min(n_pi, int(math.ceil(r * n_pi))))
                perm = torch.randperm(n_pi, device=device)
                m_t[pis[perm[:k]]] = True
                rev = pis[perm[k:]]
                if rev.numel() > 0:
                    a_t[rev] = F.one_hot(tgt[rev].clamp(0, 2), num_classes=3).float()

        logits_t0, logits_t1 = self.forward(batch, assign0, assign1)
        node_mask = self.q_former.last["node_mask"]

        def _ce(logits: Tensor, mask_flat: Tensor, tgt_flat: Tensor) -> Tensor:
            dm, _ = to_dense_batch(mask_flat, batch.batch, fill_value=False)
            dt, _ = to_dense_batch(tgt_flat.long(), batch.batch, fill_value=2)
            v = dm & node_mask
            if not v.any():
                return logits.sum() * 0.0
            lm, tm = logits[v], dt[v]
            care_w = ((tm == 2).sum().float() / (tm != 2).sum().float().clamp(min=1.0)).clamp(1.0, 15.0)
            w = lm.new_tensor([care_w.item(), care_w.item(), 1.0])
            return F.cross_entropy(lm, tm, weight=w)

        l0 = _ce(logits_t0, mask0, target_t0)
        l1 = _ce(logits_t1, mask1, target_t1)
        return {"loss": l0 + l1, "loss_t0": l0, "loss_t1": l1}

    @torch.no_grad()
    def sample_pairs(
        self,
        graph: Data,
        inputs: Sequence[str],
        *,
        num_samples: int = 16,
        steps: int = 4,
        temperature: float = 0.8,
        device: torch.device = torch.device("cpu"),
    ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Jointly sample ``num_samples`` transition pairs ``(v0, v1)`` in ``steps`` unmasking steps."""
        self.eval()
        n = int(graph.num_nodes)
        pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten().tolist()
        if not pi_indices:
            empty = {name: "x" for name in inputs}
            return [(dict(empty), dict(empty)) for _ in range(num_samples)]

        batch = Batch.from_data_list([graph] * num_samples).to(device)
        c0 = torch.full((num_samples, n), -1, dtype=torch.long, device=device)
        c1 = torch.full((num_samples, n), -1, dtype=torch.long, device=device)
        pi_tensor = torch.tensor(pi_indices, dtype=torch.long, device=device)
        per_step = max(1, int(math.ceil(len(pi_indices) / max(1, steps))))

        for s in range(max(1, steps)):
            a0 = torch.zeros((num_samples, n, 3), dtype=torch.float32, device=device)
            a1 = torch.zeros((num_samples, n, 3), dtype=torch.float32, device=device)
            if (c0 >= 0).any():
                a0[c0 >= 0] = F.one_hot(c0[c0 >= 0].clamp(0, 2), num_classes=3).float()
            if (c1 >= 0).any():
                a1[c1 >= 0] = F.one_hot(c1[c1 >= 0].clamp(0, 2), num_classes=3).float()

            l0, l1 = self.forward(batch, a0.reshape(num_samples * n, 3), a1.reshape(num_samples * n, 3))
            l0, l1 = l0[:, :n, :], l1[:, :n, :]
            is_last = s == steps - 1
            for c_mat, lg in ((c0, l0), (c1, l1)):
                for b in range(num_samples):
                    still = pi_tensor[c_mat[b, pi_tensor] < 0]
                    if still.numel() == 0:
                        continue
                    k = still.numel() if is_last else min(still.numel(), per_step)
                    if b == 0:
                        p = F.softmax(lg[0, still], dim=-1)
                        conf, pred = p.max(dim=-1)
                        top = (conf + 0.15 * (1.0 - p[:, 2])).topk(k).indices
                        c_mat[b, still[top]] = pred[top]
                    else:
                        p = F.softmax(lg[b, still] / max(1e-3, temperature), dim=-1)
                        pick = torch.multinomial(p, 1).squeeze(-1)
                        conf = p.gather(1, pick.unsqueeze(-1)).squeeze(-1)
                        u = torch.rand_like(conf).clamp(1e-6, 1.0 - 1e-6)
                        top = (torch.log(conf.clamp(min=1e-6)) - 0.5 * torch.log(-torch.log(u))).topk(k).indices
                        c_mat[b, still[top]] = pick[top]

        names = list(graph.node_names)
        name_to_node = {names[p]: p for p in pi_indices}
        c0_cpu, c1_cpu = c0.cpu().tolist(), c1.cpu().tolist()
        out: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for b in range(num_samples):
            v0 = {name: (c0_cpu[b][name_to_node[name]] if name in name_to_node and c0_cpu[b][name_to_node[name]] in (0, 1) else "x") for name in inputs}
            v1 = {name: (c1_cpu[b][name_to_node[name]] if name in name_to_node and c1_cpu[b][name_to_node[name]] in (0, 1) else "x") for name in inputs}
            out.append((v0, v1))
        return out
