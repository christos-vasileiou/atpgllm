"""Graph model accuracy split by hop distance from the fault net.

For every input with a care target, the hop distance to the nearest node on
the fault net (its driver or a cell that reads it), with wires counted in
both directions. The GIN encoder's 6 layers pass messages both ways, so a node
farther than 6 hops never hears about the fault through its own vector. The
sweep encoders reach any depth, and this split shows whether that changes the
care, value and obs heads where it should.

    PYTHONPATH=$PWD python scripts/eval/reach_by_hops.py <checkpoint> <labels_dir> \\
        --split validation --every 3 --out reach.json --per-problem reach_problems.jsonl

``value``: accuracy of the value head on care inputs. ``care``: recall,
precision, false positive rate and base rate of the care pointer at 0.5.
``obs``: the same for the obs pointer on outputs. ``problem``: share of
problems whose care inputs are all marked and right, split by whether the
farthest care input is within 6 hops. ``--per-problem`` writes one row per
problem with ``max_care_hops`` (-1 when no input is a care bit), for
``compare_decoders.py``.
"""

from __future__ import annotations

import argparse
import collections
import json
from typing import Dict, List, Sequence

import torch
from torch_geometric.data import Batch

ORDER = [str(d) for d in range(9)] + ["9-12", "13+", "unreached"]


def hops_from(sources: Sequence[int], edge_index: torch.Tensor, n: int) -> List[int]:
    """Undirected hop distance from the nearest source, -1 when unreachable."""
    adj: List[List[int]] = [[] for _ in range(n)]
    for a, b in edge_index.t().tolist():
        adj[a].append(b)
        adj[b].append(a)
    dist = [-1] * n
    frontier = list(sources)
    for s in frontier:
        dist[s] = 0
    while frontier:
        nxt = []
        for v in frontier:
            for w in adj[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    nxt.append(w)
        frontier = nxt
    return dist


def bucket(d: int) -> str:
    return "unreached" if d < 0 else (str(d) if d <= 8 else "9-12" if d <= 12 else "13+")


def _rates(tab) -> Dict[str, float]:
    tp, fp, fn, tn = tab
    return {"recall": tp / (tp + fn), "precision": tp / max(1, tp + fp), "positives": tp + fn,
            "false_positive_rate": fp / max(1, fp + tn), "negatives": fp + tn,
            "base_rate": (tp + fn) / max(1, tp + fp + fn + tn)}


def main() -> None:
    from atpgllm.graph.scripts.retest_hints import load_graph_model
    from atpgllm.graph.scripts.train_retest import ProblemGraphs, override_view_cap
    from atpgllm.training._paths import DEFAULT_SIM_CONFIG

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("labels")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--every", type=int, default=3, help="Use every k-th problem of the split.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-problem")
    ap.add_argument("--view-cap", type=int, default=None,
                    help="size encoder: build the views with this cap instead of the checkpoint's.")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model, vocab = load_graph_model(args.checkpoint, torch.device("cpu"))
    override_view_cap(model, args.view_cap)
    circuits = {}
    for line in open(f"{args.labels}/circuits_{args.split}.jsonl"):
        c = json.loads(line)
        circuits[c["netlist_key"]] = c
    builder = ProblemGraphs(circuits, json.load(open(DEFAULT_SIM_CONFIG))["gate_funcs"], vocab,
                            view=getattr(model, "view_options", None))
    graphs, keys = [], []
    for i, line in enumerate(open(f"{args.labels}/problems_{args.split}.jsonl")):
        if i % args.every:
            continue
        p = json.loads(line)
        g = builder.build(p)
        if g is not None:
            graphs.append(g)
            keys.append((p["netlist_key"], p["fault"]))
    print("graphs", len(graphs), flush=True)

    value = collections.defaultdict(lambda: [0, 0])
    care = collections.defaultdict(lambda: [0, 0, 0, 0])
    obs = collections.defaultdict(lambda: [0, 0, 0, 0])
    far = collections.defaultdict(lambda: [0, 0])
    per_problem = open(args.per_problem, "w") if args.per_problem else None
    with torch.no_grad():
        for start in range(0, len(graphs), args.batch_size):
            part = graphs[start:start + args.batch_size]
            _, queries = model(Batch.from_data_list(part))
            f = model.q_former
            nodes = f.last["nodes"]
            care_p = torch.sigmoid(f.pointer_logits("care", queries, nodes))
            one_p = torch.sigmoid(f.value_logits(queries, nodes))
            obs_p = torch.sigmoid(f.pointer_logits("obs", queries, nodes))
            for b, g in enumerate(part):
                n = g.num_nodes
                dist = hops_from([i for i in range(n) if g.fault_feats[i, 0] > 0], g.edge_index, n)
                worst, all_right = -1, True
                for i in range(n):
                    if g.pi_node_mask[i]:
                        t, p = bool(g.care_target[i] >= 0.5), bool(care_p[b, i] >= 0.5)
                        care[bucket(dist[i])][0 if (t and p) else 1 if p else 2 if t else 3] += 1
                        if t:
                            ok = bool((one_p[b, i] >= 0.5) == (g.one_target[i] >= 0.5))
                            value[bucket(dist[i])][0] += ok
                            value[bucket(dist[i])][1] += 1
                            worst = max(worst, dist[i] if dist[i] >= 0 else 99)
                            all_right &= ok and p
                    elif g.po_node_mask[i]:
                        t, p = bool(g.obs_target[i] >= 0.5), bool(obs_p[b, i] >= 0.5)
                        obs[bucket(dist[i])][0 if (t and p) else 1 if p else 2 if t else 3] += 1
                if worst >= 0:
                    group = "<=6" if worst <= 6 else ">6"
                    far[group][0] += all_right
                    far[group][1] += 1
                if per_problem:
                    key = keys[start + b]
                    per_problem.write(json.dumps({"netlist_key": key[0], "fault": key[1],
                                                  "max_care_hops": worst}) + "\n")
            print(f"{start + len(part)}/{len(graphs)}", flush=True)
    if per_problem:
        per_problem.close()

    res = {"checkpoint": args.checkpoint, "labels": args.labels, "split": args.split, "every": args.every,
           "graphs": len(graphs), "value": {}, "care": {}, "obs": {},
           "problem": {k: {"all_right": a / b, "n": b} for k, (a, b) in far.items()}}
    for k in ORDER:
        if value[k][1]:
            res["value"][k] = {"acc": value[k][0] / value[k][1], "n": value[k][1]}
        for name, tab in (("care", care), ("obs", obs)):
            if tab[k][0] + tab[k][2]:
                res[name][k] = _rates(tab[k])
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
