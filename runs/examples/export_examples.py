"""Export every output of one graph model on chosen v5 rows (2026-11-20, for the Graph Model Anatomy page).

For each row: the circuit and fault (input), then the model's outputs: care and value per input,
path per gate, observation per output, the three text heads (GTG writes a sentence from the
queries; GTC and GTM score how well a sentence fits the graph), the hint text Granite would read,
and the scripted search's patterns with the simulator's verdict. Labels from TetraMAX patterns
are kept beside each output.

GTC and GTM need the text encoder they were trained with. train_retest fine-tunes ModernBERT
(lr 1e-5) but never saves it, so these two scores use the stock ModernBERT-base and are only
approximate. GTG needs no text encoder (it reads the queries and has its own token embeddings),
so its sentence is exactly what the trained model writes.

    PYTHONPATH=$PWD python runs/examples/export_examples.py <checkpoint> <rows.jsonl> <labels dir> \\
        --rows 248 269 --out runs/examples/examples_A.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from atpgllm.graph.gate_features import GateAttributeVocab  # noqa: E402
from atpgllm.graph.losses_stage1 import GraphTextMatchingHead  # noqa: E402
from atpgllm.graph.models_stage1 import TextEncoder  # noqa: E402
from atpgllm.graph.retest_qformer import QueryGroundedTextGenerator  # noqa: E402
from atpgllm.graph.scripts.retest_hints import decode  # noqa: E402
from atpgllm.graph.scripts.train_retest import ProblemGraphs, build_model_from_args  # noqa: E402
from atpgllm.multimodal.data import netlist_key, rich_hint_text  # noqa: E402
from atpgllm.training._paths import DEFAULT_SIM_CONFIG  # noqa: E402


def r(x, n=3):
    return round(float(x), n)


@torch.no_grad()
def main():
    import retest_r6 as r6
    from hint_arms_eval import scripted_search_patterns
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("rows")
    ap.add_argument("labels")
    ap.add_argument("--rows-index", "--rows", dest="index", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ck["args"]
    vocab = GateAttributeVocab.from_dict(ck["vocab"])
    tok = AutoTokenizer.from_pretrained(a["text_model"])
    text_encoder = TextEncoder(a["text_model"]).eval()
    model = build_model_from_args(vocab, a, text_dim=text_encoder.hidden_size)
    model.gtm = GraphTextMatchingHead(256)
    model.gtg = QueryGroundedTextGenerator(len(tok), 256, query_dim=a["q_hidden"], max_len=a["text_max_len"])
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    gate_funcs = json.loads(open(DEFAULT_SIM_CONFIG).read())["gate_funcs"]

    records = [json.loads(l) for l in open(args.rows)]
    wanted = {(netlist_key(records[i]), records[i]["fault"].strip()): i for i in args.index}
    keys = {k for k, _ in wanted}
    problems, circuits, same_circuit = {}, {}, {}
    for line in open(Path(args.labels) / "problems_validation.jsonl"):
        p = json.loads(line)
        if p["netlist_key"] in keys:
            same_circuit.setdefault(p["netlist_key"], []).append(p)
            if (p["netlist_key"], p["fault"]) in wanted:
                problems[(p["netlist_key"], p["fault"])] = p
    for line in open(Path(args.labels) / "circuits_validation.jsonl"):
        c = json.loads(line)
        if c["netlist_key"] in keys:
            circuits[c["netlist_key"]] = c
    builder = ProblemGraphs(circuits, gate_funcs, vocab)

    def text_vec(sentences):
        t = tok(sentences, padding=True, truncation=True, max_length=a["text_max_len"], return_tensors="pt")
        return F.normalize(model.text_proj(text_encoder(t["input_ids"], t["attention_mask"])), dim=-1)

    out = []
    for key, i in wanted.items():
        rec, p = records[i], problems[key]
        g = builder.build(p)
        batch = Batch.from_data_list([g])
        enc, queries = model(batch)
        f = model.q_former
        nodes = f.last["nodes"]
        care = torch.sigmoid(f.pointer_logits("care", queries, nodes))[0]
        value = torch.sigmoid(f.value_logits(queries, nodes))[0]
        path = torch.sigmoid(f.pointer_logits("path", queries, nodes))[0]
        obs = torch.sigmoid(f.pointer_logits("obs", queries, nodes))[0]
        names = g.node_names
        pi, po, gate = g.pi_node_mask.tolist(), g.po_node_mask.tolist(), g.gate_node_mask.tolist()
        inputs = [{"input": names[k], "care": r(care[k]), "value_1": r(value[k]),
                   "label_care": r(p["care_freq"].get(names[k], 0)), "label_value_1": r(p["one_freq"].get(names[k], 0.5))}
                  for k in range(len(names)) if pi[k]]
        gates = sorted(({"gate": names[k], "path": r(path[k]), "label_path": r(p["path_freq"].get(names[k], 0))}
                        for k in range(len(names)) if gate[k]), key=lambda x: -x["path"])
        outputs = [{"output": names[k], "observed": r(obs[k]), "label_observed": r(p["obs_freq"].get(names[k], 0))}
                   for k in range(len(names)) if po[k]]

        # GTG: greedy sentence from the queries, and teacher-forced token accuracy on the label sentence.
        ids = torch.tensor([[tok.cls_token_id]])
        for _ in range(a["text_max_len"] - 1):
            logits = model.gtg(queries, ids, torch.ones_like(ids))
            nxt = int(logits[0, -1].argmax())
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
            if nxt == tok.sep_token_id:
                break
        generated = tok.decode(ids[0], skip_special_tokens=True).strip()
        t = tok([p["fact_text"]], return_tensors="pt", truncation=True, max_length=a["text_max_len"])
        logits = model.gtg(queries, t["input_ids"][:, :-1], t["attention_mask"][:, :-1])
        target = t["input_ids"][0, 1:]
        token_acc = r((logits[0].argmax(-1) == target).float().mean())

        # GTC and GTM against the label sentence and the other faults' sentences of the same circuit.
        others = [q["fact_text"] for q in same_circuit[key[0]] if q["fault"] != p["fault"]][:7]
        cands = [p["fact_text"]] + [s for s in dict.fromkeys(others) if s != p["fact_text"]]
        gist = queries[:, f.role_slice("gist")]
        gv = F.normalize(model.graph_proj(gist), dim=-1)[0]                     # [slots, D]
        tv = text_vec(cands)                                                   # [C, D]
        sim = (gv @ tv.t()).max(dim=0).values / 0.07                           # [C]
        gtc_prob = torch.softmax(sim, dim=0)
        gtm_prob = torch.sigmoid(model.gtm(model.graph_proj(gist).expand(len(cands), -1, -1),
                                           model.text_proj(text_encoder(*[tok(cands, padding=True, truncation=True,
                                           max_length=a["text_max_len"], return_tensors="pt")[k]
                                           for k in ("input_ids", "attention_mask")]))))
        text_heads = [{"sentence": s, "is_label": j == 0, "gtc_pick_probability": r(gtc_prob[j]),
                       "gtm_match_probability": r(gtm_prob[j])} for j, s in enumerate(cands)]

        hint, rich = decode(model, g, torch.device("cpu"))
        ins = r6.inputs_of(rec)
        attempts = scripted_search_patterns(rich, ins, 16)
        verdicts = [r6._simulate(rec, v)[0] for v in attempts]
        out.append({
            "row": i, "circuit": rec["module_name"], "fault": p["fault"], "difficulty": rec.get("difficulty"),
            "netlist": rec["netlist"], "tetramax_patterns": p["patterns"], "tetramax_example_pattern": json.loads(rec["input_vector"]),
            "label_fact_text": p["fact_text"],
            "inputs": inputs, "gates_by_path_score": gates, "outputs": outputs,
            "gtg_generated": generated, "gtg_token_accuracy_on_label": token_acc,
            "text_heads": text_heads,
            "hint_text_for_granite": rich_hint_text(rich),
            "scripted_search_attempts": [{"attempt": k + 1, "pattern": v, "detected": d} for k, (v, d) in enumerate(zip(attempts, verdicts))],
            "first_detecting_attempt": next((k + 1 for k, d in enumerate(verdicts) if d), None),
        })
    Path(args.out).write_text(json.dumps({"checkpoint": args.checkpoint,
                                          "note": "GTC and GTM use the stock ModernBERT-base: the fine-tuned text encoder was never saved.",
                                          "examples": out}, indent=1))
    for e in out:
        print(json.dumps({k: e[k] for k in ("row", "circuit", "fault", "gtg_generated", "gtg_token_accuracy_on_label",
                                            "label_fact_text", "first_detecting_attempt")}))
        for th in e["text_heads"][:3]:
            print("   ", th)


if __name__ == "__main__":
    main()
