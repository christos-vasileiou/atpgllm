"""Level-order sweep encoder with attention aggregation (arms A and A2).

Design: ``docs/superpowers/specs/2026-11-17-sweep-encoder-design.md``.

The GIN encoder (:class:`~atpgllm.graph.models_stage1.NetlistGraphEncoder`)
runs 6 layers over all nodes, so a node's vector reaches 6 hops. This encoder
updates each node once per direction, in level order, as DeepGate does: the
forward sweep goes from the inputs to the outputs, the backward sweep from the
outputs to the inputs, so one pass reaches any depth.

Each node scores the messages arriving over its fanin (forward) or fanout
(backward) with multi-head attention, the query taken from the node's own
input, and a GRU cell takes the node's input with the weighted sum as its
state. Attention lets a gate put its weight on the one wire that carries the
fault instead of averaging it with the others.

The node inputs are the same as the GIN encoder's (gate attributes, the five
structural features, the five fault flags, pin and fault-wire edge vectors),
and the output keeps its contract, ``{"node_embs": [N, d], "graph_embs":
[B, 4d]}``, so the fault queries and heads attach unchanged.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import scatter, softmax

from .gate_features import GateAttributeVocab
from .netlist_parser import NUM_STRUCTURAL_FEATURES
from .node_encoder import AttributeDecompositionEncoder
from .size.trunk import NUM_LOCAL_FEATURES, levelize, local_features


class AttentionSweep(nn.Module):
    """One direction of the sweep: level by level, attention over the edges
    that arrive at each level's nodes, then a GRU update."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"node_dim {dim} must be divisible by heads {heads}")
        self.dim, self.heads = dim, heads
        self.msg = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.cell = nn.GRUCell(dim, dim)
        # Long memory, as in the size trunk: the update gate starts biased
        # toward keeping the incoming state (about 0.88 kept per level).
        with torch.no_grad():
            self.cell.bias_hh[dim:2 * dim].fill_(2.0)

    def forward(self, x: Tensor, order: Tensor, src: Tensor, dst: Tensor, edge: Tensor,
                source_override: Optional[Tensor] = None,
                override_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """``src`` feeds ``dst``, and ``order`` is each node's level in this
        direction. ``source_override`` ``[E, d]`` replaces the sender's state on
        edges where ``override_mask`` is True (arm A2's stuck value).

        Returns the node states ``[N, d]`` and the attention weights ``[E, heads]``."""
        n, d, heads = x.size(0), self.dim, self.heads
        h = self.cell(x, torch.zeros_like(x))          # level 0: empty state
        attention = x.new_zeros((src.numel(), heads))
        if n == 0 or src.numel() == 0:
            return h, attention
        max_level = int(order.max())
        edge_level = order[dst]
        node_order = torch.argsort(order, stable=True)
        edge_order = torch.argsort(edge_level, stable=True)
        node_bounds = torch.cumsum(torch.bincount(order, minlength=max_level + 1), 0).tolist()
        edge_bounds = torch.cumsum(torch.bincount(edge_level, minlength=max_level + 1), 0).tolist()
        starts = torch.tensor([0] + node_bounds[:-1], device=order.device)
        pos = torch.empty(n, dtype=torch.long, device=order.device)
        pos[node_order] = torch.arange(n, device=order.device) - starts[order[node_order]]
        grad = torch.is_grad_enabled()
        scale = 1.0 / math.sqrt(d // heads)
        for lvl in range(1, max_level + 1):
            n0, n1 = node_bounds[lvl - 1], node_bounds[lvl]
            if n1 == n0:
                continue
            nodes = node_order[n0:n1]
            sel = edge_order[edge_bounds[lvl - 1]:edge_bounds[lvl]]
            hs = h[src[sel]]
            if source_override is not None:
                hs = torch.where(override_mask[sel].unsqueeze(-1), source_override[sel], hs)
            m = hs + self.msg(torch.cat([hs, edge[sel]], dim=-1))
            local = pos[dst[sel]]
            q = self.q(x[dst[sel]]).view(-1, heads, d // heads)
            k = self.k(m).view(-1, heads, d // heads)
            v = self.v(m).view(-1, heads, d // heads)
            a = softmax((q * k).sum(-1) * scale, local, num_nodes=n1 - n0)          # [e, heads]
            agg = scatter(a.to(v.dtype).unsqueeze(-1) * v, local, dim=0, dim_size=n1 - n0, reduce="sum")
            new = self.cell(x[nodes], self.norm(self.o(agg.reshape(-1, d))))
            if grad:
                h = h.index_copy(0, nodes, new.to(h.dtype))
                attention = attention.index_copy(0, sel, a.to(attention.dtype))
            else:
                h.index_copy_(0, nodes, new.to(h.dtype))
                attention.index_copy_(0, sel, a.to(attention.dtype))
        return h, attention


def fanout_cone(edge_index: Tensor, num_nodes: int, sources: Tensor) -> Tensor:
    """Nodes reachable forward from ``sources`` (sources included), ``[N]`` bool."""
    reach = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
    reach[sources] = True
    src, dst = edge_index[0], edge_index[1]
    while True:
        hit = torch.zeros_like(reach)
        hit[dst[reach[src]]] = True
        grown = reach | hit
        if torch.equal(grown, reach):
            return reach
        reach = grown


class SweepEncoder(nn.Module):
    """Forward then backward attention sweep, ``rounds`` times.

    ``dual=True`` is arm A2. A good forward sweep runs with the fault flags off,
    and a faulty forward sweep with the same weights runs with them on and with
    a learned stuck-at vector in place of the driver's state on the fault net's
    wires. Outside the fault net's fanout cone the faulty state is the good
    state. The backward sweep reads the good state, the faulty state and their
    difference."""

    def __init__(self, vocab: GateAttributeVocab, node_dim: int = 256, heads: int = 4,
                 rounds: int = 1, dual: bool = False, per_attr_dim: int = 16,
                 attr_hidden: int = 128, local_features: bool = False) -> None:
        """``local_features=True`` (arm A-local) replaces the r3s structural
        features, whose depth and port position are divided by circuit-wide
        maxima, with arm S's six size-free ones (log levels, log degrees, port
        flags), computed here from the graph."""
        super().__init__()
        if dual and rounds != 1:
            raise ValueError("dual=True (arm A2) supports rounds=1 only")
        self.config = {"node_dim": node_dim, "heads": heads, "rounds": rounds, "dual": dual,
                       "local_features": local_features}
        self.rounds, self.dual, self.local_features = rounds, dual, local_features
        self.attr = AttributeDecompositionEncoder.from_vocab(
            vocab, per_attr_dim=per_attr_dim,
            structural_dim=NUM_LOCAL_FEATURES if local_features else NUM_STRUCTURAL_FEATURES,
            hidden_dim=attr_hidden, out_dim=node_dim)
        self.driver_pin_emb = nn.Embedding(vocab.num_pins, node_dim)
        self.sink_pin_emb = nn.Embedding(vocab.num_pins, node_dim)
        self.fault_edge_emb = nn.Parameter(torch.zeros(node_dim))
        nn.init.normal_(self.fault_edge_emb, std=0.02)
        self.fwd = AttentionSweep(node_dim, heads)
        self.bwd = AttentionSweep(node_dim, heads)
        self.out = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.LayerNorm(node_dim))
        if dual:
            self.stuck_emb = nn.Embedding(2, node_dim)
            self.mix = nn.Sequential(nn.Linear(3 * node_dim, node_dim), nn.LayerNorm(node_dim))
        self.out_dim = node_dim
        self.graph_dim = 4 * node_dim
        self.last_attention: Dict[str, Tensor] = {}

    @staticmethod
    def levels(data) -> Tuple[Tensor, Tensor]:
        level, rlevel = getattr(data, "level", None), getattr(data, "rlevel", None)
        if level is None or rlevel is None:
            level, rlevel = levelize(data.edge_index.cpu(), int(data.num_nodes))
        return level.to(data.edge_index.device), rlevel.to(data.edge_index.device)

    def node_features(self, data, level: Tensor, rlevel: Tensor) -> Tensor:
        """The continuous node features: the r3s five, or arm S's six size-free ones."""
        if not self.local_features:
            return data.structural_feats
        device = data.edge_index.device
        is_po = data.po_node_mask.bool().cpu()
        is_pi = ~data.gate_node_mask.bool().cpu() & ~is_po
        return local_features(data.edge_index.cpu(), int(data.num_nodes), level.cpu(), rlevel.cpu(),
                              is_pi, is_po).to(device)

    def edge_vectors(self, data, with_fault: bool = True) -> Tensor:
        e = self.driver_pin_emb(data.edge_pins[:, 0]) + self.sink_pin_emb(data.edge_pins[:, 1])
        fault_edge = getattr(data, "fault_edge", None)
        if with_fault and fault_edge is not None:
            e = e + fault_edge.to(e.dtype).unsqueeze(-1) * self.fault_edge_emb
        return e

    def encode_fault_free(self, data) -> Tensor:
        """Run the fault-free forward sweep once per circuit so multiple faults can reuse it."""
        level, rlevel = self.levels(data)
        src, dst = data.edge_index[0], data.edge_index[1]
        fault_feats = getattr(data, "fault_feats", None)
        n_nodes = data.gate_attrs.size(0)
        zero_fault = (
            torch.zeros_like(fault_feats)
            if fault_feats is not None
            else data.structural_feats.new_zeros((n_nodes, 5))
        )
        feats = self.node_features(data, level, rlevel)
        x_good = self.attr(data.gate_attrs, feats, zero_fault)
        good, _ = self.fwd(x_good, level, src, dst, self.edge_vectors(data, with_fault=False))
        return good

    def _dual(
        self,
        data,
        level: Tensor,
        rlevel: Tensor,
        *,
        good_cache: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        src, dst = data.edge_index[0], data.edge_index[1]
        fault_feats = getattr(data, "fault_feats", None)
        if fault_feats is None:
            fault_feats = data.structural_feats.new_zeros((data.gate_attrs.size(0), 5))
        fault_edge = getattr(data, "fault_edge", None)
        if fault_edge is None:
            fault_edge = data.structural_feats.new_zeros(src.numel())
        feats = self.node_features(data, level, rlevel)
        if good_cache is None:
            x_good = self.attr(data.gate_attrs, feats, torch.zeros_like(fault_feats))
            good, _ = self.fwd(x_good, level, src, dst, self.edge_vectors(data, with_fault=False))
        else:
            good = good_cache.to(device=data.gate_attrs.device)
        x_faulty = self.attr(data.gate_attrs, feats, fault_feats)
        e = self.edge_vectors(data)
        on_fault_net = fault_edge > 0.5
        stuck = self.stuck_emb((fault_feats[src, 4] > 0.5).long())             # [E, d]
        faulty, a_fwd = self.fwd(x_faulty, level, src, dst, e,
                                 source_override=stuck, override_mask=on_fault_net)
        cone = fanout_cone(data.edge_index, good.size(0), dst[on_fault_net])
        faulty = torch.where(cone.unsqueeze(-1), faulty, good)
        discrepancy = faulty - good
        start = self.mix(torch.cat([good, faulty, discrepancy], dim=-1))
        bwd, a_bwd = self.bwd(start, rlevel, dst, src, e)
        self.last_attention = {"fwd": a_fwd.detach(), "bwd": a_bwd.detach()}
        return {"x": self.out(torch.cat([faulty, bwd], dim=-1)), "fwd": faulty, "bwd": bwd,
                "fwd_good": good, "fwd_faulty": faulty, "discrepancy": discrepancy}

    def forward(self, data, *, good_cache: Optional[Tensor] = None) -> Dict[str, Tensor]:
        level, rlevel = self.levels(data)
        src, dst = data.edge_index[0], data.edge_index[1]
        extra: Dict[str, Tensor] = {}
        if self.dual:
            extra = self._dual(data, level, rlevel, good_cache=good_cache)
            x, fwd, bwd = extra.pop("x"), extra.pop("fwd"), extra.pop("bwd")
        else:
            x = self.attr(data.gate_attrs, self.node_features(data, level, rlevel),
                          getattr(data, "fault_feats", None))
            e = self.edge_vectors(data)
            for _ in range(self.rounds):
                fwd, a_fwd = self.fwd(x, level, src, dst, e)
                bwd, a_bwd = self.bwd(fwd, rlevel, dst, src, e)
                x = self.out(torch.cat([fwd, bwd], dim=-1))
            self.last_attention = {"fwd": a_fwd.detach(), "bwd": a_bwd.detach()}
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        graph = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch),
                           global_add_pool(x, batch), -global_max_pool(-x, batch)], dim=-1)
        return {"node_embs": x, "graph_embs": graph, "fwd": fwd, "bwd": bwd, **extra}
