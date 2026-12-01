"""Phase 0 data utilities, 3-valued Good/Fault simulator, and PyG builders for
Generative Graph ATPG (Tracks 1 and 2).

Key design points:
- Individual-pattern sampling: for explicit generative models (E1, E2, E3),
  each training step samples ONE valid minimal-care pattern ``x^(j)`` uniformly
  from ``problem["pattern_list"]`` instead of averaged ``care_freq``/``one_freq``.
- Exact 3-valued Good Machine propagation (``propagate_3valued``) on top of
  ``OptimizedNetlist``: used by E1-Prop (partial assignment conditioning) and
  I2 (fault-list-free Good Machine excitation memory).
- Fast node-level stuck-at + transition fault simulator (``fast_sa_tf_fault_drop``):
  used for canonical greedy marginal-coverage ordering in Phase 0 and live
  digital fault-dropping during I1 training/inference and Stage 2 RL rollouts.
"""

from __future__ import annotations

import json
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor
from torch_geometric.data import Data

from atpgllm.graph.dataset import _circuit_graph
from atpgllm.graph.fault_context import attach_atpg_context
from atpgllm.graph.netlist_parser import GraphRejected, ParsedNetlistGraph
from atpgllm.graph.retest_labels import ProblemTargets, attach_retest_targets, cop_signal_probability
from atpgllm.graph.size.trunk import levelize, local_features


# ---------------------------------------------------------------------
# Exact 3-valued Good Machine propagation & fast SA/TF fault dropping
# ---------------------------------------------------------------------

_X = "x"


def _resolve(machine: Dict[str, Any], val: Any) -> Any:
    if isinstance(val, int):
        return val
    if val is _X or val == "x" or val == "X":
        return _X
    if isinstance(val, str) and val.isdigit():
        return int(val)
    for _ in range(20):
        if val not in machine:
            return _X
        nex = machine[val]
        if nex is val or nex == val:
            return nex
        val = nex
        if isinstance(val, int) or val is _X:
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    return _X


def _eval_lut(lut: List[int], args: List[int]) -> int:
    idx = 0
    for i, a in enumerate(args):
        idx |= (a << i)
    return lut[idx]


def _eval_3valued_gate(lut_or_fn: Any, args: List[Any]) -> Any:
    unknown = [i for i, a in enumerate(args) if a is _X]
    if not unknown:
        return _eval_lut(lut_or_fn, args) if isinstance(lut_or_fn, list) else int(bool(lut_or_fn(*args)))
    if len(unknown) > 6:
        # Guard against exponential blowup on pathological wide gates
        return _X
    values = set()
    for fill in range(1 << len(unknown)):
        full = list(args)
        for j, idx in enumerate(unknown):
            full[idx] = (fill >> j) & 1
        out = _eval_lut(lut_or_fn, full) if isinstance(lut_or_fn, list) else int(bool(lut_or_fn(*full)))
        values.add(out)
        if len(values) > 1:
            return _X
    return values.pop()


def propagate_3valued(compiled: Any, input_vector: Mapping[str, Any]) -> Dict[str, Any]:
    """Exact 3-valued Good Machine propagation over a compiled ``OptimizedNetlist``.

    Parameters
    ----------
    compiled : OptimizedNetlist
        Pre-compiled topologically sorted netlist from ``fault_sim``.
    input_vector : Mapping[str, Any]
        Mapping ``{net_name: 0 | 1 | 'x'}``. Unspecified PIs default to ``'x'``.

    Returns
    -------
    dict[str, int | str]
        Net name -> ``0``, ``1``, or ``'x'``.
    """
    machine: Dict[str, Any] = {}
    for net in getattr(compiled, "input_nets", ()):
        raw = input_vector.get(net, _X)
        if isinstance(raw, int) and raw in (0, 1):
            machine[net] = raw
        elif str(raw).strip() in ("0", "1"):
            machine[net] = int(str(raw).strip())
        else:
            machine[net] = _X
    for net, raw in input_vector.items():
        if net not in machine:
            if isinstance(raw, int) and raw in (0, 1):
                machine[net] = raw
            elif str(raw).strip() in ("0", "1"):
                machine[net] = int(str(raw).strip())
            else:
                machine[net] = _X

    unevaluated = []
    for instr in compiled.instructions:
        typ = instr[0]
        if typ == "assign_const":
            _, net, val = instr
            machine.setdefault(net, int(val))
        elif typ == "assign_net":
            _, net, src = instr
            machine[net] = _resolve(machine, src)
        elif typ == "gate":
            _, out_net, lut_or_fn, sym_names, input_map, _ = instr
            args = []
            ok = True
            for sym in sym_names:
                p_net = input_map.get(sym)
                if p_net is None:
                    ok = False
                    break
                args.append(_resolve(machine, p_net))
            if not ok:
                unevaluated.append(instr)
                continue
            machine[out_net] = _eval_3valued_gate(lut_or_fn, args)

    for _ in range(3):
        if not unevaluated:
            break
        still = []
        for instr in unevaluated:
            _, out_net, lut_or_fn, sym_names, input_map, _ = instr
            args = [_resolve(machine, input_map[s]) if s in input_map else _X for s in sym_names]
            machine[out_net] = _eval_3valued_gate(lut_or_fn, args)
        unevaluated = still

    return machine


def node_values_from_machine(
    parsed: ParsedNetlistGraph,
    machine: Mapping[str, Any],
) -> Tensor:
    """Encode 3-valued Good Machine net values as ``[N, 3]`` one-hot ``(val_0, val_1, val_x)``."""
    n = len(parsed.gates)
    out = torch.zeros((n, 3), dtype=torch.float32)
    driven: Dict[int, str] = {}
    for net, drivers in parsed.net_drivers.items():
        if drivers:
            driven.setdefault(drivers[0], net)
    for idx, gate in enumerate(parsed.gates):
        if gate.cell in ("<PI>", "<PPI>", "<PO>", "<PPO>"):
            net = gate.inst
        else:
            net = driven.get(idx)
        val = machine.get(net, _X) if net is not None else _X
        if val == 0:
            out[idx, 0] = 1.0
        elif val == 1:
            out[idx, 1] = 1.0
        else:
            out[idx, 2] = 1.0
    return out


def _propagate_bad_from_net(
    compiled: Any,
    good_machine: Mapping[str, Any],
    fault_net: str,
    stuck_val: int,
    output_nets: Sequence[str],
) -> bool:
    """Fast single-fault propagation check given an already computed ``good_machine``."""
    g_site = good_machine.get(fault_net, _X)
    if g_site is _X or g_site == stuck_val:
        return False
    out_set = set(output_nets)
    if fault_net in out_set:
        return True

    bad = dict(good_machine)
    bad[fault_net] = stuck_val
    affected = {fault_net}

    for instr in compiled.instructions:
        typ = instr[0]
        if typ == "assign_net":
            _, net, src = instr
            if net == fault_net:
                continue
            if src in affected:
                v = _resolve(bad, src)
                bad[net] = v
                gv = good_machine.get(net, _X)
                if gv is not _X and v is not _X and gv != v:
                    affected.add(net)
                    if net in out_set:
                        return True
        elif typ == "gate":
            _, out_net, lut_or_fn, sym_names, input_map, dep_set = instr
            if out_net == fault_net:
                continue
            if not (dep_set & affected):
                continue
            args = [_resolve(bad, input_map[s]) if s in input_map else _X for s in sym_names]
            v = _eval_3valued_gate(lut_or_fn, args)
            bad[out_net] = v
            gv = good_machine.get(out_net, _X)
            if gv is not _X and v is not _X and gv != v:
                affected.add(out_net)
                if out_net in out_set:
                    return True
    return False


def fast_detect_vector_sa(
    compiled: Any,
    candidate_nets: Sequence[str],
    output_nets: Sequence[str],
    input_vector: Mapping[str, Any],
) -> Tuple[Set[str], Set[str], Dict[str, Any]]:
    """Return ``(detected_sa0_nets, detected_sa1_nets, good_machine)`` for one vector."""
    gm = propagate_3valued(compiled, input_vector)
    det_sa0: Set[str] = set()
    det_sa1: Set[str] = set()
    for net in candidate_nets:
        gv = gm.get(net, _X)
        if gv == 1:
            if _propagate_bad_from_net(compiled, gm, net, 0, output_nets):
                det_sa0.add(net)
        elif gv == 0:
            if _propagate_bad_from_net(compiled, gm, net, 1, output_nets):
                det_sa1.add(net)
    return det_sa0, det_sa1, gm


def fast_detect_pair_sa_tf(
    compiled: Any,
    candidate_nets: Sequence[str],
    output_nets: Sequence[str],
    v0: Mapping[str, Any],
    v1: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fast exact 3-valued stuck-at + transition fault detection for one entry.

    - For a static entry (``v1 is None``): evaluates ``v0`` for ``sa0`` and ``sa1``.
    - For a transition pair ``(v0, v1)``:
      * ``sa0``/``sa1`` = union of stuck-at faults detected by ``v0`` and ``v1``.
      * ``str`` (slow-to-rise, 0->1, ``t01``): ``good(T0)[net] == 0`` AND ``sa0`` detected on ``T1``.
      * ``stf`` (slow-to-fall, 1->0, ``t10``): ``good(T0)[net] == 1`` AND ``sa1`` detected on ``T1``.
    """
    sa0_0, sa1_0, gm0 = fast_detect_vector_sa(compiled, candidate_nets, output_nets, v0)
    if v1 is None:
        return {
            "sa0": sa0_0,
            "sa1": sa1_0,
            "t01": set(),
            "t10": set(),
            "gm0": gm0,
            "gm1": None,
        }
    sa0_1, sa1_1, gm1 = fast_detect_vector_sa(compiled, candidate_nets, output_nets, v1)
    t01 = {net for net in sa0_1 if gm0.get(net, _X) == 0}
    t10 = {net for net in sa1_1 if gm0.get(net, _X) == 1}
    return {
        "sa0": sa0_0 | sa0_1,
        "sa1": sa1_0 | sa1_1,
        "t01": t01,
        "t10": t10,
        "gm0": gm0,
        "gm1": gm1,
    }


def node_to_net_map(parsed: ParsedNetlistGraph) -> Tuple[List[Optional[str]], Dict[str, int]]:
    """Map graph node index -> driven net name, and net name -> primary driver node index."""
    net_to_node: Dict[str, int] = {}
    node_nets: List[Optional[str]] = [None] * len(parsed.gates)
    for net, drivers in parsed.net_drivers.items():
        if drivers:
            idx = drivers[0]
            net_to_node[net] = idx
            if node_nets[idx] is None:
                node_nets[idx] = net
    for idx, gate in enumerate(parsed.gates):
        if gate.cell in ("<PI>", "<PPI>", "<PO>", "<PPO>"):
            node_nets[idx] = gate.inst
            net_to_node.setdefault(gate.inst, idx)
    return node_nets, net_to_node


def shortest_hop_distances(edge_index: Tensor, num_nodes: int, sources: Sequence[int]) -> Tensor:
    """Undirected shortest-path hop distance from ``sources`` to every node (unreached = num_nodes)."""
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    for u, v in zip(src, dst):
        adj[u].append(v)
        adj[v].append(u)
    dist = [num_nodes] * num_nodes
    q: deque[int] = deque()
    for s in sources:
        if 0 <= s < num_nodes and dist[s] > 0:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        nd = dist[u] + 1
        for v in adj[u]:
            if dist[v] > nd:
                dist[v] = nd
                q.append(v)
    return torch.tensor(dist, dtype=torch.long)


# ---------------------------------------------------------------------
# Explicit Individual-Pattern Graph Builder (Track 1)
# ---------------------------------------------------------------------


def pattern_dict_to_tensors(
    node_names: Sequence[str],
    pi_mask: Tensor,
    care_dict: Mapping[str, int],
) -> Tuple[Tensor, Tensor]:
    """Convert one minimal-care pattern ``{port: 0|1}`` into per-node tensors.

    Returns
    -------
    pi_class : Tensor[N] (long)
        Target class per node: ``0`` = value 0, ``1`` = value 1, ``2`` = don't-care (x).
    pi_care : Tensor[N] (float)
        ``1.0`` where PI is a care bit (0 or 1), ``0.0`` otherwise.
    """
    n = len(node_names)
    pi_class = torch.full((n,), 2, dtype=torch.long)
    pi_care = torch.zeros(n, dtype=torch.float32)
    is_pi = pi_mask.tolist()
    for i, name in enumerate(node_names):
        if not is_pi[i]:
            continue
        if name in care_dict:
            v = int(care_dict[name])
            if v in (0, 1):
                pi_class[i] = v
                pi_care[i] = 1.0
    return pi_class, pi_care


class GenProblemGraphs:
    """Builds PyG graphs for Track 1 generative models with individual-pattern sampling.

    Caches parsed base graphs, topological levels, and compiled ``OptimizedNetlist``
    instances per circuit so repeated builds over the same circuit are fast.
    """

    def __init__(
        self,
        circuits: Dict[str, dict],
        gate_funcs: Dict[str, Any],
        vocab: Any,
        *,
        use_prop: bool = False,
        compute_hops: bool = False,
        compute_sp: bool = True,
    ) -> None:
        self.circuits = circuits
        self.gate_funcs = gate_funcs
        self.vocab = vocab
        self.use_prop = use_prop
        self.compute_hops = compute_hops
        self.compute_sp = compute_sp
        self._sp: Dict[str, Optional[Dict[str, float]]] = {}
        self._compiled: Dict[str, Any] = {}
        self._base: Dict[str, Tuple[ParsedNetlistGraph, Data]] = {}
        self.rejected = 0

    def compiled_netlist(self, key: str) -> Any:
        if key not in self._compiled:
            os.environ.setdefault("FAULT_SIM_BACKEND", "fast")
            from atpgllm.training.tools import simulation_model

            self._compiled[key] = simulation_model(self.circuits[key]["netlist"])
        return self._compiled[key]

    def signal_probability(self, key: str) -> Optional[Dict[str, float]]:
        if not self.compute_sp:
            return None
        if key not in self._sp:
            try:
                self._sp[key] = cop_signal_probability(self.compiled_netlist(key))
            except Exception:
                self._sp[key] = None
        return self._sp[key]

    def base_graph(self, key: str) -> Tuple[ParsedNetlistGraph, Data]:
        if key not in self._base:
            circuit = self.circuits[key]
            parsed, base = _circuit_graph(
                circuit["netlist"],
                self.gate_funcs,
                self.vocab,
                circuit.get("scan_chain") or "",
            )
            level, rlevel = levelize(base.edge_index, int(base.num_nodes))
            base.level = level
            base.rlevel = rlevel
            is_po = base.po_node_mask.bool()
            is_pi = (~base.gate_node_mask.bool()) & (~is_po)
            base.local_feats = local_features(base.edge_index, int(base.num_nodes), level, rlevel, is_pi, is_po)
            self._base[key] = (parsed, base)
        return self._base[key]

    def build(
        self,
        problem: dict,
        *,
        rng: Optional[random.Random] = None,
        pattern_index: Optional[int] = None,
    ) -> Optional[Data]:
        """Build a graph for ``problem``, sampling ONE individual pattern from ``pattern_list``."""
        key = problem["netlist_key"]
        circuit = self.circuits[key]
        record = {
            "netlist": circuit["netlist"],
            "fault": problem["fault"],
            "input_vector": problem["example_input_vector"],
        }
        try:
            parsed, base = self.base_graph(key)
            data = base.clone()
            attach_atpg_context(data, parsed, self.gate_funcs, record)
        except GraphRejected:
            self.rejected += 1
            return None

        t = ProblemTargets(
            fault=problem["fault"],
            inputs=problem["inputs"],
            outputs=problem["outputs"],
            patterns=problem["patterns"],
            care_freq=problem["care_freq"],
            one_freq=problem["one_freq"],
            path_freq=problem["path_freq"],
            obs_freq=problem["obs_freq"],
        )
        attach_retest_targets(data, parsed, t, self.signal_probability(key))

        plist = problem.get("pattern_list") or []
        if plist:
            if pattern_index is not None:
                entry = plist[pattern_index % len(plist)]
            elif rng is not None:
                entry = rng.choice(plist)
            else:
                entry = plist[0]
            care_dict = entry["care"] if isinstance(entry, dict) and "care" in entry else entry
        else:
            # Fallback if reading legacy retest_labels without pattern_list
            raw_vec = problem["example_input_vector"]
            if isinstance(raw_vec, str):
                raw_vec = json.loads(raw_vec)
            care_dict = {
                k: int(str(v).strip())
                for k, v in raw_vec.items()
                if str(v).strip() in ("0", "1")
            }

        pi_class, pi_care = pattern_dict_to_tensors(data.node_names, data.pi_node_mask, care_dict)
        data.pattern_class = pi_class       # [N] long in {0, 1, 2(x)}
        data.pattern_care = pi_care         # [N] float in {0.0, 1.0}
        data.netlist_key = key
        data.fault_str = problem["fault"]

        if self.compute_hops:
            sources = data.target_node_mask.nonzero().flatten().tolist()
            data.fault_hops = shortest_hop_distances(data.edge_index, int(data.num_nodes), sources)

        return data


def load_gen_split(
    labels_dir: str | Sequence[str],
    split: str,
    limit: int = 0,
    seed: int = 42,
) -> Tuple[List[dict], Dict[str, dict]]:
    """Load ``(problems, circuits)`` from ``gen_labels_v5`` (or legacy ``retest_labels_v5``)."""
    dirs = [labels_dir] if isinstance(labels_dir, (str, os.PathLike)) else list(labels_dir)
    circuits: Dict[str, dict] = {}
    problems: List[dict] = []
    for directory in dirs:
        with open(os.path.join(directory, f"circuits_{split}.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                circuits[c["netlist_key"]] = c
        with open(os.path.join(directory, f"problems_{split}.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                problems.append(json.loads(line))
    if seed is not None:
        random.Random(seed).shuffle(problems)
    if limit and limit > 0:
        problems = problems[:limit]
    return problems, circuits


# ---------------------------------------------------------------------
# Implicit Program Dataset Loader (Track 2)
# ---------------------------------------------------------------------


@dataclass
class ProgramCircuitSample:
    doc_id: str
    netlist_key: str
    netlist: str
    inputs: List[str]
    outputs: List[str]
    entries: List[Dict[str, Any]]
    ref_sa_cov: float
    ref_tf_cov: float
    ref_cycles: int
    L_compact: int
    graph: Data
    parsed: ParsedNetlistGraph
    net_to_node: Dict[str, int]
    node_nets: List[Optional[str]]


def load_program_split(
    programs_dir: str,
    split: str,
    limit: int = 0,
) -> List[dict]:
    path = os.path.join(programs_dir, f"programs_{split}.jsonl")
    rows: List[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def build_program_sample(
    row: dict,
    gate_funcs: Dict[str, Any],
    vocab: Any,
) -> Optional[ProgramCircuitSample]:
    """Parse one ``gen_programs_v1`` record into a fault-free graph + canonical step data."""
    try:
        parsed, base = _circuit_graph(row["netlist"], gate_funcs, vocab, row.get("scan_chain") or "")
        base = base.clone()
    except GraphRejected:
        return None
    level, rlevel = levelize(base.edge_index, int(base.num_nodes))
    base.level = level
    base.rlevel = rlevel
    is_po = base.po_node_mask.bool()
    is_pi = (~base.gate_node_mask.bool()) & (~is_po)
    base.local_feats = local_features(base.edge_index, int(base.num_nodes), level, rlevel, is_pi, is_po)
    node_nets, net_to_node = node_to_net_map(parsed)
    return ProgramCircuitSample(
        doc_id=row["doc_id"],
        netlist_key=row["netlist_key"],
        netlist=row["netlist"],
        inputs=row["inputs"],
        outputs=row["outputs"],
        entries=row["entries"],
        ref_sa_cov=float(row.get("ref_sa_cov", 1.0)),
        ref_tf_cov=float(row.get("ref_tf_cov", 1.0)),
        ref_cycles=int(row.get("ref_cycles", 0)),
        L_compact=int(row.get("L_compact", 0)),
        graph=base,
        parsed=parsed,
        net_to_node=net_to_node,
        node_nets=node_nets,
    )
