"""View tokens of one re-test problem, for the bounded-view encoder (arm S).

Per circuit, once: the net graph from the simulator model (levels, COP,
truth tables), the cut spectrum (four gist tokens), the map from nets to the
parser's nodes, and the local size-free node features. Per problem: the
bounded view of the fault (:func:`~atpgllm.graph.size.fovea.build_view`),
mapped to nodes.

The net graph folds ``assign`` aliases into their source net, while the
parser keeps an ``<ASSIGN>`` node and its output port. So after mapping, the
token set is closed forward through ``<ASSIGN>`` nodes to the output ports
they feed, and the parser's own driver of the fault net is a fault token.
Without that closure 9% of v5 validation faults (output ports that are
aliases) had no fault token and no output in view.

Everything is stored per node (``view_mask``, ``view_role``, ``view_hops``,
``local_feats``, ``level``, ``rlevel``) or per graph (``spectrum [1, S]``,
``view_stuck [1]``), so PyG batching needs nothing special.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from torch import Tensor

from ..fault_context import parse_fault
from ..netlist_parser import GraphRejected, ParsedNetlistGraph
from .fault_head import ROLES, view_tokens
from .fovea import build_view
from .netgraph import NetGraph, build_netgraph
from .spectrum import circuit_spectrum
from .trunk import levelize, local_features

FAULT, PATH = ROLES.index("fault"), ROLES.index("path")


@dataclass
class CircuitView:
    graph: NetGraph
    node_of_net: Dict[str, int]
    net_drivers: Dict[str, List[int]]
    succ: List[List[int]]
    passes: Tensor          # [N] bool: <ASSIGN> or <PO> node, reached through the closure
    spectrum: Tensor        # [1, S]
    level: Tensor
    rlevel: Tensor
    local_feats: Tensor


def circuit_view(netlist: str, parsed: ParsedNetlistGraph, base) -> CircuitView:
    """Per-circuit part. ``base`` is the parser's PyG graph of the circuit."""
    from atpgllm.training.tools import simulation_model

    try:
        graph = build_netgraph(simulation_model(netlist))
    except Exception as exc:  # the simulator model refuses the netlist
        raise GraphRejected("view_model", str(exc)[:200]) from exc
    node_of_net: Dict[str, int] = {}
    for i, gate in enumerate(parsed.gates):
        if gate.cell == "<PI>":
            node_of_net[gate.inst] = i
    for net, nodes in parsed.net_drivers.items():
        if nodes and parsed.gates[nodes[0]].cell != "<PI>":
            node_of_net.setdefault(net, nodes[0])
    n = int(base.num_nodes)
    succ: List[List[int]] = [[] for _ in range(n)]
    for u, v in base.edge_index.t().tolist():
        succ[u].append(v)
    is_po = base.po_node_mask.bool()
    passes = is_po.clone()
    for i, gate in enumerate(parsed.gates):
        if gate.cell == "<ASSIGN>":
            passes[i] = True
    level, rlevel = levelize(base.edge_index, n)
    is_pi = ~base.gate_node_mask.bool() & ~is_po
    local = local_features(base.edge_index, n, level, rlevel, is_pi, is_po)
    spectrum = torch.from_numpy(circuit_spectrum(graph)).float().unsqueeze(0)
    return CircuitView(graph, node_of_net, dict(parsed.net_drivers), succ, passes, spectrum,
                       level, rlevel, local)


def attach_view(data, cv: CircuitView, fault: str, *, cap: int = 256, side_cap: int = 64,
                justify: bool = True) -> None:
    """Per-problem part: view tokens of ``fault`` on the problem graph ``data``."""
    spec = parse_fault(fault)
    net = cv.graph.resolve(spec.net)
    if net not in cv.graph.level:
        raise GraphRejected("view_fault_net_unknown", spec.net)
    view = build_view(cv.graph, net, cap=cap, side_cap=side_cap, justify=justify)
    tokens = view_tokens(view, cv.graph)
    n = int(data.num_nodes)
    role = torch.full((n,), -1, dtype=torch.long)
    hops = torch.zeros(n)
    for name, r, h in zip(tokens["nets"], tokens["roles"], tokens["hops"]):
        i = cv.node_of_net.get(name)
        if i is not None and role[i] < 0:
            role[i], hops[i] = r, float(h)
    for i in cv.net_drivers.get(spec.net, []):
        role[i], hops[i] = FAULT, 0.0
    stack = torch.nonzero(role >= 0).flatten().tolist()
    while stack:
        u = stack.pop()
        for v in cv.succ[u]:
            if role[v] < 0 and bool(cv.passes[v]):
                role[v], hops[v] = PATH, hops[u] + 1.0
                stack.append(v)
    data.view_mask = role >= 0
    data.view_role = role.clamp(min=0)
    data.view_hops = hops
    data.view_stuck = torch.tensor([spec.stuck_at], dtype=torch.long)
    data.spectrum = cv.spectrum
    data.level = cv.level
    data.rlevel = cv.rlevel
    data.local_feats = cv.local_feats
