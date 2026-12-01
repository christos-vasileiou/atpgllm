"""Bounded-view size encoder (arm S), under the re-test fault queries.

Design: ``docs/superpowers/specs/2026-11-18-size-arm-design.md``.

1. Trunk, once per circuit and without the fault: the level-order attention
   sweep of arm A (:class:`~atpgllm.graph.sweep_encoder.AttentionSweep`),
   forward then backward, on the gate attributes and six size-free local
   features (log levels, log degrees, port flags). No feature is divided by
   a circuit-wide maximum, so a gate keeps its vector when the circuit
   around it grows.
2. Fault head, per fault: the size round's transformer
   (:class:`~atpgllm.graph.size.fault_head.FaultHead`) over the view tokens
   (fault, fanin, path and side roles, log hop distance, stuck value) plus
   four gist tokens from the circuit's cut spectrum.
3. Output: the fault head's vector on view nodes, the trunk vector elsewhere,
   and ``view_mask``. The model passes the mask to the queries, which then
   read only view tokens, and pointers outside the view score lowest.

``wiring=True`` (arm S-W, ``docs/superpowers/specs/2026-11-19-size-wiring-design.md``)
adds a fault sweep between the trunk and the fault head. The fault head alone
sees the view as a set of tokens and never learns which token drives which.
The wiring sweep runs arm A's attention sweep, forward then backward, over the
view's own subgraph: the view nodes and the edges whose two ends are both in
the view. It starts from the trunk vectors with the token roles and the stuck
value on the fault tokens, and marks the edges that leave a fault token. Nets
outside the view keep their fault-free trunk vectors. Its cost depends on the
view size only, never on the circuit size.

The view tokens come from :mod:`atpgllm.graph.size.problem_view`, attached
by ``ProblemGraphs`` when the checkpoint's encoder is ``size``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import to_dense_batch

from .gate_features import GateAttributeVocab
from .node_encoder import AttributeDecompositionEncoder
from .size.fault_head import ROLES, FaultHead
from .size.spectrum import spectrum_dim
from .size.trunk import NUM_LOCAL_FEATURES
from .sweep_encoder import AttentionSweep, SweepEncoder


class BoundedViewEncoder(nn.Module):
    def __init__(self, vocab: GateAttributeVocab, node_dim: int = 256, heads: int = 4, head_layers: int = 2,
                 head_heads: int = 4, per_attr_dim: int = 16, attr_hidden: int = 128,
                 wiring: bool = False) -> None:
        super().__init__()
        self.config = {"node_dim": node_dim, "heads": heads, "head_layers": head_layers, "wiring": wiring}
        self.wiring = wiring
        self.attr = AttributeDecompositionEncoder.from_vocab(
            vocab, per_attr_dim=per_attr_dim, structural_dim=NUM_LOCAL_FEATURES,
            hidden_dim=attr_hidden, out_dim=node_dim)
        self.driver_pin_emb = nn.Embedding(vocab.num_pins, node_dim)
        self.sink_pin_emb = nn.Embedding(vocab.num_pins, node_dim)
        self.fwd = AttentionSweep(node_dim, heads)
        self.bwd = AttentionSweep(node_dim, heads)
        self.out = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.LayerNorm(node_dim))
        self.head = FaultHead(node_dim, spectrum_dim(), layers=head_layers, heads=head_heads)
        if wiring:
            self.wire_role = nn.Embedding(len(ROLES), node_dim)
            self.wire_stuck = nn.Embedding(2, node_dim)
            self.wire_fault_edge = nn.Parameter(torch.zeros(node_dim))
            self.wire_fwd = AttentionSweep(node_dim, heads)
            self.wire_bwd = AttentionSweep(node_dim, heads)
            self.wire_out = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.LayerNorm(node_dim))
        self.out_dim = node_dim
        self.graph_dim = 4 * node_dim

    def trunk(self, data) -> Tensor:
        """Fault-free node vectors ``[N, d]``. Nothing here reads the fault."""
        level, rlevel = SweepEncoder.levels(data)
        src, dst = data.edge_index[0], data.edge_index[1]
        x = self.attr(data.gate_attrs, data.local_feats, None)
        e = self.driver_pin_emb(data.edge_pins[:, 0]) + self.sink_pin_emb(data.edge_pins[:, 1])
        fwd, _ = self.fwd(x, level, src, dst, e)
        bwd, _ = self.bwd(fwd, rlevel, dst, src, e)
        return self.out(torch.cat([fwd, bwd], dim=-1))

    @staticmethod
    def view_subgraph(edge_index: Tensor, view_mask: Tensor, idx: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Edges whose two ends are in the view, renumbered to positions in
        ``idx``: local ``src``, local ``dst`` and the ids of the kept edges."""
        src, dst = edge_index[0], edge_index[1]
        keep = torch.nonzero(view_mask[src] & view_mask[dst]).flatten()
        local = torch.full((view_mask.numel(),), -1, dtype=torch.long, device=idx.device)
        local[idx] = torch.arange(idx.numel(), device=idx.device)
        return local[src[keep]], local[dst[keep]], keep

    def wire_view(self, data, h: Tensor, idx: Tensor, tok_batch: Tensor, edge_index=None) -> Tensor:
        """Trunk vectors of the view nodes after the wiring sweep, ``[len(idx), d]``.
        Only view nodes and edges inside the view enter the sweep. ``edge_index``
        replaces the graph's edges (tests scramble the wiring with it)."""
        edge_index = data.edge_index if edge_index is None else edge_index
        src, dst, keep = self.view_subgraph(edge_index, data.view_mask, idx)
        level, rlevel = SweepEncoder.levels(data)
        roles = data.view_role[idx]
        is_fault = (roles == ROLES.index("fault")).unsqueeze(-1).to(h.dtype)
        stuck = data.view_stuck.view(-1)[tok_batch].long().clamp(0, 1)
        x = h[idx] + self.wire_role(roles) + is_fault * self.wire_stuck(stuck)
        e = self.driver_pin_emb(data.edge_pins[keep, 0]) + self.sink_pin_emb(data.edge_pins[keep, 1])
        e = e + is_fault[src] * self.wire_fault_edge
        # Dense ranks of the levels inside the view keep every edge pointing to
        # a later step, and the number of steps is at most the view size.
        rank = torch.unique(level[idx], return_inverse=True)[1]
        rrank = torch.unique(rlevel[idx], return_inverse=True)[1]
        fwd, _ = self.wire_fwd(x, rank, src, dst, e)
        bwd, _ = self.wire_bwd(fwd, rrank, dst, src, e)
        return h[idx] + self.wire_out(torch.cat([fwd, bwd], dim=-1))

    def forward(self, data) -> Dict[str, Tensor]:
        for name in ("view_mask", "local_feats", "spectrum"):
            if not hasattr(data, name):
                raise ValueError(f"graph has no {name}: build it with ProblemGraphs(view=view_options(args))")
        h = self.trunk(data)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
        B = int(data.num_graphs) if hasattr(data, "num_graphs") else 1
        idx = torch.nonzero(data.view_mask).flatten()
        tok_batch = batch[idx]
        h_view = self.wire_view(data, h, idx, tok_batch) if self.wiring else h[idx]
        tokens, valid = to_dense_batch(h_view, tok_batch, batch_size=B)
        roles, _ = to_dense_batch(data.view_role[idx], tok_batch, batch_size=B)
        hops, _ = to_dense_batch(data.view_hops[idx], tok_batch, batch_size=B)
        z = self.head.forward_batch(tokens, roles, hops, valid, data.view_stuck.view(-1),
                                    data.spectrum.view(B, -1))
        node = h.clone()
        node[idx] = z[valid]
        graph = torch.cat([global_mean_pool(node, batch), global_max_pool(node, batch),
                           global_add_pool(node, batch), -global_max_pool(-node, batch)], dim=-1)
        return {"node_embs": node, "graph_embs": graph, "trunk": h, "view_mask": data.view_mask}
