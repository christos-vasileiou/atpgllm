"""Continuous propagation and controlling signals read from one Good/Bad net table.

A simulation shows, for every net, its good and its bad (faulty) value. A *D-net*
is a net whose two definite values differ. The fault effect starts at the fault
site and travels along D-nets toward the primary outputs, and a gate passes it on
only when its other (side) inputs hold values that do not block it.

``propagation``: share of the PO-reaching fanout cone of the fault that carries the
fault effect. ``controlling``: share of the side inputs of the gates the effect
has reached that hold a value compatible with passing it. Both are 0 when the
fault is not activated and 1 when the vector detects it, and both are smoothed by
:func:`sensitize`.

Neither needs TetraMAX to flag anything. The values come from the table and the
structure from the compiled netlist (``OptimizedNetlist.instructions``).
"""
import math
from collections import deque
from itertools import product
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

# Gates with more side inputs than this are skipped (cells have far fewer).
MAX_SIDE_INPUTS = 10


def _bit(value: Any) -> Optional[int]:
    """0 or 1 for a definite value, None for x, NaN or anything unreadable."""
    if isinstance(value, str):
        value = value.strip()
        return int(value) if value in ("0", "1") else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number in (0.0, 1.0) else None


def sensitize(ratio: float) -> float:
    """``(1 + ratio)^3`` shifted to zero and scaled to [0, 1].

    A convex map: the last stretch toward a full path is worth more than the
    first. Zero stays zero so an attempt with no signal scores like no attempt.
    """
    ratio = min(1.0, max(0.0, ratio))
    return ((1.0 + ratio) ** 3 - 1.0) / 7.0


def _is_constant(net: str) -> bool:
    return isinstance(net, str) and net.isdigit()


class SignalGraph:
    """Fanout structure of a compiled netlist, built once per netlist.

    ``records[i]`` is ``(out_net, lut, syms, input_map, input_nets)``; aliases
    (``assign_net``) have no LUT, no symbols and a single input.
    """

    def __init__(self, netlist: Any, output_nets: Optional[List[str]] = None):
        self.records: List[Tuple[str, Any, Tuple[str, ...], Optional[Dict[str, str]], List[str]]] = []
        self.consumers: Dict[str, List[int]] = {}
        producer: Dict[str, int] = {}
        for instruction in netlist.instructions:
            kind = instruction[0]
            if kind == "gate":
                _, out_net, lut, syms, input_map, _deps = instruction
                inputs = [input_map[s] for s in syms if s in input_map]
                record = (out_net, lut, tuple(syms), dict(input_map), inputs)
            elif kind == "assign_net":
                _, out_net, source = instruction
                inputs = [source]
                record = (out_net, None, (), None, inputs)
            else:
                continue
            index = len(self.records)
            self.records.append(record)
            producer[out_net] = index
            for net in set(inputs):
                if not _is_constant(net):
                    self.consumers.setdefault(net, []).append(index)

        self.producer: Dict[str, int] = producer
        resolved_outputs = output_nets if output_nets is not None else getattr(netlist, "output_nets", None) or []
        self.output_nets: Tuple[str, ...] = tuple(resolved_outputs)

        # Gate levels to the nearest PO; the keys are the nets that reach a PO.
        self.dist: Dict[str, int] = {}
        queue = deque()
        for net in resolved_outputs:
            self.dist[net] = 0
            queue.append(net)
        while queue:
            net = queue.popleft()
            index = producer.get(net)
            if index is None:
                continue
            for source in self.records[index][4]:
                if source not in self.dist and not _is_constant(source):
                    self.dist[source] = self.dist[net] + 1
                    queue.append(source)
        self._cones: Dict[str, FrozenSet[str]] = {}

    def cone(self, fault_net: str) -> FrozenSet[str]:
        """The fault net and every net it feeds that can still reach a PO."""
        cone = self._cones.get(fault_net)
        if cone is None:
            seen: Set[str] = {fault_net}
            queue = deque([fault_net])
            while queue:
                net = queue.popleft()
                for index in self.consumers.get(net, ()):
                    out_net = self.records[index][0]
                    if out_net not in seen and out_net in self.dist:
                        seen.add(out_net)
                        queue.append(out_net)
            cone = self._cones[fault_net] = frozenset(seen)
        return cone

    def resolve_driver(self, net: str, need: int) -> Tuple[str, int, Optional[int]]:
        """Trace back through single-input buffers, inverters and aliases to a driver gate.

        Returns ``(target_net, target_need, record_index)``. ``record_index`` is
        None when the chain reaches a primary input or scan cell with no gate
        driver in the graph.
        """
        cur_net = net
        cur_need = int(need)
        seen: Set[str] = set()
        while cur_net not in seen:
            seen.add(cur_net)
            index = self.producer.get(cur_net)
            if index is None:
                return cur_net, cur_need, None
            _, lut, syms, input_map, inputs = self.records[index]
            if lut is None:
                if len(inputs) == 1 and not _is_constant(inputs[0]):
                    cur_net = inputs[0]
                    continue
                return cur_net, cur_need, None
            if input_map is None:
                return cur_net, cur_need, index
            var_nets = []
            for sym in syms:
                src = input_map.get(sym)
                if src is not None and not _is_constant(src) and src not in var_nets:
                    var_nets.append(src)
            if len(var_nets) != 1:
                return cur_net, cur_need, index
            single_net = var_nets[0]
            outs = []
            for bit in (0, 1):
                args = [
                    int(input_map[s]) if _is_constant(input_map[s]) else bit
                    for s in syms
                ]
                outs.append(_evaluate(lut, args))
            if outs[0] == outs[1]:
                return cur_net, cur_need, index
            cur_need = 0 if outs[0] == cur_need else 1
            cur_net = single_net
        return cur_net, cur_need, self.producer.get(cur_net)


def signal_graph(netlist: Any, gate_funcs: Any = None) -> Optional[SignalGraph]:
    """The cached :class:`SignalGraph` of a netlist, None when its structure is unknown.

    The fast simulator's ``OptimizedNetlist`` already holds the compiled gates. The
    TetraMAX backend's ``SimulationNetlist`` keeps ports only, so its Verilog text is
    compiled once with the gate library into an ``OptimizedNetlist`` that serves as
    the structure (net names are the same, the values still come from TetraMAX).
    """
    graph = getattr(netlist, "_signal_graph", None)
    if graph is None:
        structure = netlist
        if not getattr(netlist, "instructions", None):
            text = getattr(netlist, "netlist", None)
            if not isinstance(text, str) or not gate_funcs:
                return None
            from fault_sim import OptimizedNetlist
            from atpgllm.training.reward_function_factory import RewardFunctionFactory
            try:
                structure = OptimizedNetlist(text, gate_funcs, RewardFunctionFactory.DECL_RE,
                                             RewardFunctionFactory.NAME_RE)
            except Exception:
                return None
            if not structure.instructions:
                return None
        graph = SignalGraph(structure, getattr(netlist, "output_nets", None))
        try:
            netlist._signal_graph = graph
        except AttributeError:
            pass
    return graph


def _evaluate(lut: Any, args: List[int]) -> int:
    if isinstance(lut, list):
        index = 0
        for position, value in enumerate(args):
            index |= value << position
        return lut[index]
    return int(bool(lut(*args)))


def _side_score(record, good: Dict[str, Any], bad: Dict[str, Any],
                d_nets: Set[str]) -> Tuple[int, int]:
    """(side inputs, correctly assigned side inputs) of one gate the effect reached.

    A side input is correct when its value is 0 or 1 and some completion of the
    gate's other side inputs lets the fault effect through. That is the exact
    cell-level condition, so complex cells (AOI, OAI) need no controlling-value
    table, and a gate that already passes the effect has every side input correct.
    """
    _, lut, syms, input_map, _ = record
    if lut is None or input_map is None:
        return 0, 0
    d_values: Dict[int, Tuple[int, int]] = {}
    side_values: Dict[int, Optional[int]] = {}
    for position, sym in enumerate(syms):
        net = input_map.get(sym)
        if net is None:
            return 0, 0
        if _is_constant(net):
            side_values[position] = int(net)
        elif net in d_nets:
            d_values[position] = (_bit(good.get(net)), _bit(bad.get(net)))
        else:
            g, b = _bit(good.get(net)), _bit(bad.get(net))
            side_values[position] = g if g is not None and g == b else None
    sides = sorted(side_values)
    if not d_values or not sides or len(sides) > MAX_SIDE_INPUTS:
        return 0, 0

    compatible: Dict[int, Set[int]] = {position: set() for position in sides}
    for assignment in product((0, 1), repeat=len(sides)):
        good_args = [0] * len(syms)
        bad_args = [0] * len(syms)
        for position, (g, b) in d_values.items():
            good_args[position], bad_args[position] = g, b
        for position, value in zip(sides, assignment):
            good_args[position] = bad_args[position] = value
        if _evaluate(lut, good_args) != _evaluate(lut, bad_args):
            for position, value in zip(sides, assignment):
                compatible[position].add(value)
    correct = sum(side_values[p] is not None and side_values[p] in compatible[p] for p in sides)
    return len(sides), correct


def attempt_signals(graph: SignalGraph, good: Dict[str, Any], bad: Dict[str, Any],
                    fault_net: str, activated: bool, detected: bool) -> Dict[str, float]:
    """Raw ratios in [0, 1] for one simulated vector.

    ``propagation``: D-nets / nets of the PO-reaching cone present in the table.
    ``controlling``: correctly assigned side inputs / side inputs, over the gates
    that read a D-net. ``depth``: how far the deepest D-net is from the fault
    site toward the nearest PO, a diagnostic. A detecting vector scores 1 on all
    three, so a broad dead-end region can never outrank it; a vector that does
    not activate the fault scores 0.
    """
    if detected:
        return {"propagation": 1.0, "controlling": 1.0, "depth": 1.0}
    if not activated:
        return {"propagation": 0.0, "controlling": 0.0, "depth": 0.0}

    cone = graph.cone(fault_net)
    if len(cone) == 1 and graph.dist.get(fault_net) != 0:
        # The fault net feeds nothing the structure can follow (a tie net, whose
        # consumers read a constant): a lone D-net would otherwise score as a full path.
        return {"propagation": 0.0, "controlling": 0.0, "depth": 0.0}
    present = [net for net in cone if net in good and net in bad]
    d_nets = {net for net in present
              if _bit(good[net]) is not None and _bit(bad[net]) is not None
              and _bit(good[net]) != _bit(bad[net])}
    propagation = len(d_nets) / len(present) if present else 0.0

    depth = 0.0
    start = graph.dist.get(fault_net)
    if d_nets and start is not None:
        nearest = min(graph.dist[net] for net in d_nets if net in graph.dist)
        depth = 1.0 if start == 0 else min(1.0, max(0.0, 1.0 - nearest / start))

    total = correct = 0
    visited: Set[int] = set()
    for net in d_nets:
        for index in graph.consumers.get(net, ()):
            record = graph.records[index]
            if index in visited or record[0] not in graph.dist:
                continue
            visited.add(index)
            sides, right = _side_score(record, good, bad, d_nets)
            total += sides
            correct += right
    if total:
        controlling = correct / total
    else:
        # No gate to pass: the effect either already sits on a PO or never moved.
        controlling = 1.0 if any(graph.dist.get(net) == 0 for net in d_nets) else 0.0
    return {"propagation": propagation, "controlling": controlling, "depth": depth}


# Energy bands for staged_v4 causal energy-descent rewards.
ENERGY_INVALID = 1.0
ENERGY_UNACT_HIGH = 0.90
ENERGY_UNACT_LOW = 0.75
ENERGY_ACT_HIGH = 0.70
ENERGY_ACT_FLOOR = 0.35
ENERGY_DETECTED = 0.0

DEFAULT_ENERGY_WEIGHTS = (0.40, 0.35, 0.25)  # (depth, controlling, propagation)


def _shown_bit(value: Any) -> Any:
    bit = _bit(value)
    return bit if bit is not None else "x"


def excitation_proximity(
    graph: SignalGraph,
    good: Dict[str, Any],
    fault_net: str,
    stuck_at: int,
    *,
    max_candidates: int = 4,
) -> Dict[str, Any]:
    """Gate-level excitation proximity in [0, 1] for the driver of ``fault_net``.

    Walks back through single-input buffers/inverters/aliases to the nearest
    multi-input gate driving ``fault_net`` (tracking required polarity) and
    computes ``1 - h_min / m``, where ``h_min`` is the minimum number of driver
    inputs that must change to produce the excitation value and ``m`` is the
    number of unique non-constant inputs of that gate. Unknown (``x``) inputs
    count as mismatches.
    """
    need = 1 - int(stuck_at)
    target_net, target_need, index = graph.resolve_driver(fault_net, need)
    if index is None:
        return {
            "proximity": 0.0,
            "target_net": target_net,
            "target_need": target_need,
            "driver": None,
            "min_flips": 1,
            "fix_candidates": [{target_net: target_need}],
        }

    out_net, lut, syms, input_map, _ = graph.records[index]
    if lut is None or input_map is None:
        return {
            "proximity": 0.0,
            "target_net": target_net,
            "target_need": target_need,
            "driver": None,
            "min_flips": 1,
            "fix_candidates": [{target_net: target_need}],
        }

    var_nets: List[str] = []
    for sym in syms:
        src = input_map.get(sym)
        if src is None:
            return {
                "proximity": 0.0,
                "target_net": target_net,
                "target_need": target_need,
                "driver": None,
                "min_flips": None,
                "fix_candidates": [],
            }
        if not _is_constant(src) and src not in var_nets:
            var_nets.append(src)

    cur_inputs = {n: _shown_bit(good.get(n)) for n in var_nets}
    m = len(var_nets)
    if m == 0 or m > MAX_SIDE_INPUTS:
        return {
            "proximity": 0.0,
            "target_net": target_net,
            "target_need": target_need,
            "driver": {"out": out_net, "need": target_need, "inputs": cur_inputs},
            "min_flips": None,
            "fix_candidates": [],
        }

    var_pos = {n: pos for pos, n in enumerate(var_nets)}
    cur_bits = [_bit(good.get(n)) for n in var_nets]
    min_flips: Optional[int] = None
    candidates: List[Dict[str, int]] = []
    for assignment in product((0, 1), repeat=m):
        args = [
            int(input_map[s]) if _is_constant(input_map[s]) else assignment[var_pos[input_map[s]]]
            for s in syms
        ]
        if _evaluate(lut, args) != target_need:
            continue
        diffs = {
            var_nets[j]: assignment[j]
            for j in range(m)
            if cur_bits[j] != assignment[j]
        }
        flips = len(diffs)
        if min_flips is None or flips < min_flips:
            min_flips = flips
            candidates = [diffs]
        elif flips == min_flips and len(candidates) < max_candidates:
            candidates.append(diffs)

    if min_flips is None:
        proximity = 0.0
    elif min_flips == 0:
        proximity = 1.0
    else:
        proximity = max(0.0, min(1.0, 1.0 - min_flips / m))

    return {
        "proximity": proximity,
        "target_net": target_net,
        "target_need": target_need,
        "driver": {
            "out": out_net,
            "need": target_need,
            "inputs": cur_inputs,
            "min_flips": min_flips,
            "fix_candidates": candidates,
        },
        "min_flips": min_flips,
        "fix_candidates": candidates,
    }


def d_frontier_blockers(
    graph: SignalGraph,
    good: Dict[str, Any],
    bad: Dict[str, Any],
    fault_net: str,
    *,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """D-frontier gates closest to a PO with their minimal unblocking side assignments."""
    cone = graph.cone(fault_net)
    present = [net for net in cone if net in good and net in bad]
    d_nets = {
        net for net in present
        if _bit(good[net]) is not None and _bit(bad[net]) is not None
        and _bit(good[net]) != _bit(bad[net])
    }
    if not d_nets:
        return []

    visited: Set[int] = set()
    frontier: List[Tuple[int, int, str, Dict[str, Any]]] = []
    for net in d_nets:
        for index in graph.consumers.get(net, ()):
            if index in visited:
                continue
            visited.add(index)
            record = graph.records[index]
            out_net, lut, syms, input_map, _ = record
            if out_net not in graph.dist or out_net in d_nets:
                continue
            if lut is None or input_map is None:
                continue

            d_values: Dict[int, Tuple[int, int]] = {}
            d_inputs: Dict[str, str] = {}
            side_nets: List[str] = []
            valid_record = True
            for position, sym in enumerate(syms):
                src = input_map.get(sym)
                if src is None:
                    valid_record = False
                    break
                if _is_constant(src):
                    continue
                if src in d_nets:
                    g, b = _bit(good.get(src)), _bit(bad.get(src))
                    if g is None or b is None:
                        valid_record = False
                        break
                    d_values[position] = (g, b)
                    d_inputs[src] = f"{g}/{b}"
                elif src not in side_nets:
                    side_nets.append(src)
            if not valid_record or not d_values or len(side_nets) > MAX_SIDE_INPUTS:
                continue

            side_pos = {n: pos for pos, n in enumerate(side_nets)}
            cur_side = [_bit(good.get(n)) if _bit(good.get(n)) == _bit(bad.get(n)) else None for n in side_nets]
            best_flips: Optional[int] = None
            best_fix: Optional[Dict[str, Dict[str, Any]]] = None
            for assignment in product((0, 1), repeat=len(side_nets)):
                good_args = [0] * len(syms)
                bad_args = [0] * len(syms)
                for position, sym in enumerate(syms):
                    src = input_map[sym]
                    if _is_constant(src):
                        good_args[position] = bad_args[position] = int(src)
                    elif position in d_values:
                        good_args[position], bad_args[position] = d_values[position]
                    else:
                        val = assignment[side_pos[src]]
                        good_args[position] = bad_args[position] = val
                if _evaluate(lut, good_args) == _evaluate(lut, bad_args):
                    continue
                diffs = {
                    side_nets[j]: {
                        "cur": cur_side[j] if cur_side[j] is not None else "x",
                        "need": assignment[j],
                    }
                    for j in range(len(side_nets))
                    if cur_side[j] != assignment[j]
                }
                flips = len(diffs)
                if best_flips is None or flips < best_flips:
                    best_flips = flips
                    best_fix = diffs

            propagatable = 0 if best_fix is not None else 1
            entry = {
                "out": out_net,
                "dist_to_po": graph.dist[out_net],
                "d_inputs": d_inputs,
                "blocking_sides": best_fix if best_fix is not None else {},
            }
            frontier.append((propagatable, graph.dist[out_net], out_net, entry))

    frontier.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in frontier[:limit]]


def state_energy(
    graph: Optional[SignalGraph],
    good: Dict[str, Any],
    bad: Dict[str, Any],
    fault_net: str,
    stuck_at: int,
    activated: bool,
    detected: bool,
    *,
    weights: Tuple[float, float, float] = DEFAULT_ENERGY_WEIGHTS,
) -> Dict[str, float]:
    """Dimensionless circuit-state energy in [0, 1] with strict regime separation.

    - Detected at a PO: ``0.0``
    - Activated, not detected: ``[0.35, 0.70]`` from depth, controlling, propagation
    - Valid call, unactivated: ``[0.75, 0.90]`` from driver gate excitation proximity
    - Invalid / prior state (handled by caller): ``1.0``
    """
    if detected:
        return {
            "energy": ENERGY_DETECTED,
            "excitation_proximity": 1.0,
            "propagation": 1.0,
            "controlling": 1.0,
            "depth": 1.0,
        }
    if not activated:
        proximity = 0.0
        if graph is not None:
            info = excitation_proximity(graph, good, fault_net, stuck_at)
            proximity = min(1.0, max(0.0, float(info["proximity"])))
        span = ENERGY_UNACT_HIGH - ENERGY_UNACT_LOW
        energy = max(ENERGY_UNACT_LOW, min(ENERGY_UNACT_HIGH, ENERGY_UNACT_HIGH - span * proximity))
        return {
            "energy": energy,
            "excitation_proximity": proximity,
            "propagation": 0.0,
            "controlling": 0.0,
            "depth": 0.0,
        }
    if graph is None:
        return {
            "energy": ENERGY_ACT_HIGH,
            "excitation_proximity": 1.0,
            "propagation": 0.0,
            "controlling": 0.0,
            "depth": 0.0,
        }
    sig = attempt_signals(graph, good, bad, fault_net, True, False)
    w_d, w_c, w_p = weights
    w_sum = w_d + w_c + w_p
    progress = (w_d * sig["depth"] + w_c * sig["controlling"] + w_p * sig["propagation"]) / w_sum
    progress = min(1.0, max(0.0, progress))
    span = ENERGY_ACT_HIGH - ENERGY_ACT_FLOOR
    energy = ENERGY_ACT_FLOOR + span * (1.0 - progress)
    return {
        "energy": energy,
        "excitation_proximity": 1.0,
        "propagation": sig["propagation"],
        "controlling": sig["controlling"],
        "depth": sig["depth"],
    }


def causal_snapshot(
    graph: Optional[SignalGraph],
    good: Dict[str, Any],
    bad: Dict[str, Any],
    fault_net: str,
    stuck_at: int,
    output_nets: Sequence[str],
    *,
    frontier_limit: int = 3,
) -> Dict[str, Any]:
    """Compact physical bottleneck summary for ``FAULT_SIM_TOOL_VIEW=causal``."""
    diff_pos = [
        po for po in output_nets
        if _bit(good.get(po)) is not None and _bit(bad.get(po)) is not None
        and _bit(good.get(po)) != _bit(bad.get(po))
    ]
    if diff_pos:
        return {"status": "detected", "diff_pos": diff_pos}

    fg, fb = _bit(good.get(fault_net)), _bit(bad.get(fault_net))
    activated = fg is not None and fb is not None and fg != fb
    if not activated:
        need = 1 - int(stuck_at)
        payload: Dict[str, Any] = {
            "status": "unactivated",
            "fault": {"net": fault_net, "good": _shown_bit(good.get(fault_net)), "need": need},
        }
        if graph is not None:
            info = excitation_proximity(graph, good, fault_net, stuck_at)
            payload["driver"] = info["driver"]
            if info["driver"] is None:
                payload["fix_candidates"] = info["fix_candidates"]
        return payload

    payload = {
        "status": "blocked",
        "fault": {"net": fault_net, "good": fg, "bad": fb},
        "d_frontier": (
            d_frontier_blockers(graph, good, bad, fault_net, limit=frontier_limit)
            if graph is not None else []
        ),
    }
    return payload
