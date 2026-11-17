# Level-order sweep encoder for the graph model (arms A and A2)

Date: 2026-11-17. Status: approved by the user on 2026-11-17 ("commit the work on bridges-retest. launch the jobs on juno"), with the two open questions answered: the three arms G, A and A2 all run on juno, and the branch `sweep-encoder` starts from `bridges-retest` after its pending work was committed (0b24020, 5d8bf71, d05a55d, not pushed).

## Intent

The graph model behind the graph decoder (checkpoint r3s) encodes a netlist with 6 bidirectional GIN layers, so a node's own vector reaches 6 hops. On 6,040 held-out v4 problems (measured 2026-11-17, `depth_reach.py` in the session scratchpad):

- care recall holds past 6 hops (0.93 to 0.96), because the queries read every node
- value accuracy on care inputs falls from 0.88 at 5 to 6 hops to about 0.74 at 8 and beyond
- obs recall falls from 4 hops on (0.94 at 4, 0.75 at 6, 0.71 at 7)
- 10% of problems have a care input beyond 6 hops, and the share grows with circuit size

The user wants a second version of the graph model whose encoder sweeps the circuit in logic order, forward and then backward, as DeepGate does, with the same fault queries and heads on top. The question is how attaching the queries to a full-depth encoder changes the results.

## Goals

1. Arm A: a level-order sweep encoder with attention-weighted aggregation and the fault flags in the node features, plugged under the existing `RoleQueryFormer` and heads with no change to them.
2. Arm A2: arm A plus a second, faulty forward sweep, so each node carries a good state and a faulty state and the backward sweep reads both.
3. A comparison against the 6-layer GIN encoder on the same data, losses and steps, read by hop distance, by circuit kind and by detection.

## Non-goals

- No Granite or latent channel work. `atpgllm/multimodal/loading.py` does not need to load sweep checkpoints. It must fail with a clear message if handed one.
- No AIG conversion. Library cells stay as nodes, because the care, path and obs labels are defined on these cells and ports.
- No change to the fault queries, the heads, the losses, the label tables or the decoder loop.
- No large-netlist work (crops, windows, caching across faults). That stays with the size stack.

## Anti-goals

- A result that cannot be attributed. Arm A must differ from its control only in the encoder. A2 must differ from A only in the faulty sweep.
- Breaking r3s. Existing checkpoints and launchers must load and behave exactly as before when no new flag is given.

## Constraints

- Work goes in libatpgllm, on branch `sweep-encoder` made from `bridges-retest` at d05a55d, in the worktree `libatpgllm_sweep-encoder`, following the atpg-repos skill.
- Training runs on juno H200 (r3s ran there: 20,000 steps, batch 64, one GPU, within a 16 h job). Every job over 1 h gets a Notion Experiment runs row (notion-runs skill), and every result gets Results rows.
- Graph-only detection uses the fast simulator (`FAULT_SIM_BACKEND=fast`), which agreed with TetraMAX on 4,392 of 4,392 attempts.
- All created files must be group `trela`.

## Approaches considered

| | Where the fault enters | Trade-off | Decision |
|---|---|---|---|
| A | fault flags in the node features of one sweep, the graph swept again per fault | the cleanest test of reach, only the encoder changes, same cost per fault as r3s | **first** |
| A2 | A plus a faulty forward sweep with the stuck value injected at the fault net | builds good versus faulty into the structure, like a fault simulator, but adds a second change | **second, after A** |
| B | fault-free sweep once per circuit, fault only through the queries (DeepGate's own setting) | cheapest and scales, but node vectors know nothing of the fault, and the value head leans on them | rejected: the user wants gates to tell the faulty wire from the others |
| C | cached fault-free sweep plus a short fault sweep over the fault's cones | most work | not now |

Aggregation: the user chose attention-weighted sums over averages, so a gate can put its weight on the one fanin (or fanout) that carries the fault instead of diluting it by the gate's input count.

## Design

### Starting point

`atpgllm/graph/size/trunk.py` has `TopoSweepTrunk`: one forward and one backward sweep in level order, a GRU cell per direction, mean aggregation, pin embeddings on edges, output `node_embs [N, 256]`. It is tested (`tests/graph/test_size_trunk.py`) and untrained. The new encoder reuses its level batching (`_sweep`) and replaces the aggregation.

### Arm A encoder (`SweepEncoder`, new module beside `dag_gin.py`)

Inputs are the same tensors the GIN encoder reads: `gate_attrs`, `structural_feats` (the r3s five, including port_position), `fault_feats`, `edge_index`, `edge_pins`, `fault_edge`, `batch`. Using the r3s features, not the trunk's log-scaled local features, keeps the encoder the only change. Builder's note: the trunk's `prepare` adds `level` and `rlevel`. The new encoder needs those too, computed once per graph when the graph is built.

Per node: `x = AttributeDecompositionEncoder(gate_attrs, structural_feats, fault_feats)` as in r3s, `[N, 256]`. Per wire: `e = driver_pin_emb + sink_pin_emb + fault_edge · fault_edge_emb`, `[E, 256]`, as in r3s.

Forward sweep, level 1 to the last level, all nodes of a level together. For node v with fanin set U:

```
m_u      = h_u + MLP([h_u, e_uv])                       message from driver u      [d]
score_uk = (Wq_k x_v) · (Wk_k m_u) / sqrt(d / K)        head k, query from v's own input
a_uk     = softmax over u in U of score_uk               per head, over v's fanin only
agg_v    = LayerNorm(Wo [ sum_u a_uk Wv_k m_u ]_k)       K heads concatenated, projected
h_v      = GRUCell(input = x_v, state = agg_v)
```

Level-0 nodes (inputs, constants) take `GRUCell(x_v, 0)`, as the trunk does. Backward sweep: the same over fanout, from the outputs back, with `x` replaced by the forward state (the trunk's pattern) and the query taken from that forward state. Output: `node_embs = LayerNorm(Linear([h_fwd, h_bwd]))`, `[N, 256]`. Keep the trunk's update-gate bias (about 0.88 kept per level at the start). Default K = 4 heads, a flag. The softmax per receiving node uses `torch_geometric.utils.softmax` with the receiver index.

Optional flag `--sweep-rounds R` (default 1): repeat forward then backward R times, each round starting from the last round's output. DeepGate iterates its propagation. The builder should check the DeepGate paper for its round count before choosing a value to test.

### Arm A2 additions

1. Good forward sweep: the arm A forward sweep with `fault_feats` and `fault_edge` set to zero. This state does not depend on the fault.
2. Faulty forward sweep: the same weights, the real fault flags, and every message on a wire with `fault_edge = 1` replaced by a learned stuck vector `s[stuck value]` (2 × 256). Nodes outside the fault net's fanout cone keep their good state. The simplest correct version runs the faulty sweep over all nodes and then copies the good state outside the cone. Restricting work to the cone is an optimisation left to the builder.
3. Backward sweep: input per node `Linear([h_good, h_faulty, h_faulty − h_good])`, then the arm A backward sweep.
4. Output as in arm A.

Builder's note: v5 faults are net faults (`sa0 <net>`). A fault on a primary input net has its driver at level 0, so the injection is still on the wires leaving it. A fault on an output net reaches the PO node through one wire.

### Wiring

- `RetestGraphModel` gains `encoder: "gin" | "sweep" | "sweep2"` (A is `sweep`, A2 is `sweep2`), saved in the checkpoint `args`. A missing key means `gin`, so r3s loads unchanged.
- `train_retest.py`: flags `--encoder`, `--sweep-heads`, `--sweep-rounds`. `ProblemGraphs.build` adds levels when the encoder needs them.
- Every place that rebuilds the model from checkpoint args must pass the encoder fields: `retest_hints.load_graph_model`, `retest_graph_only.py`, `scripts/eval/adapt_per_circuit.py` and `search_labels.py` if they are on the branch. `multimodal/loading.py` raises a clear error for non-gin checkpoints.
- `sp_head` (COP signal probability) and all query losses stay as they are.

## Evaluation

Arms, all trained on `retest_labels_v5` with the r3s hyperparameters (20,000 steps, batch 64, lr 1e-4, `--state-cells`, `--text-weight 1`, same seed and eval set), from scratch:

1. G: the 6-layer GIN encoder (the matched control)
2. A: sweep encoder, attention, fault flags
3. A2: A plus the faulty sweep

r3s is reported beside them as a reference. It is not the control, because it was built over three stages from R2 and R3.

Measurements, every arm on the same rows:

1. The training eval: care, path and obs average precision, value accuracy, split by combinational, scan and state bits.
2. Hop-distance split: the 2026-11-17 measurement moved into the repo as `scripts/eval/reach_by_hops.py`, run on v4 validation and v5 validation. Buckets 0 to 8, 9 to 12, 13 and more.
3. Detection: hints from each checkpoint, then the decoder with 16 attempts on the 603 v5 rows (as in the brief, r3s 73.1 / 85.9 / 92.9), by kind and by the farthest care input's hop distance. Paired differences by bootstrap over circuits, as `hint_arms_eval report` does.
4. Cost: encode time per graph and peak memory, training time per step.

The branch has the decoder with `--attempts` and the report options that compare several arms against a base (`--base`, `--methods`), committed in 5d8bf71.

Proposed reading rule (the user can change it before the runs): A beats G if first-attempt detection improves with a 95% interval above zero, or if the value accuracy and obs recall beyond 6 hops improve by at least 5 points without loss within 6 hops. A2 is judged against A the same way.

## Risks the builder should check early

- Memory with gradients: the trunk copies the state once per level (`index_copy`), so autograd keeps L copies of `[N, 256]`. Measure on the deepest v5 batch in the smoke. A list of per-level states gathered at the end is the fallback.
- Speed: one Python step per level. v4 and v5 depths are small, but a batch takes the depth of its deepest graph.
- Attention over a single fanin: softmax is 1, which is correct. Nodes with no fanin take the empty state.

## Tests

- Shapes and defaults: `encoder` missing in args gives the GIN model, and an r3s state dict loads with no missing keys.
- Level order: in the forward sweep a node's state changes when any ancestor's features change and does not change when a non-ancestor's do. The mirror holds for the backward sweep.
- Attention: weights sum to 1 over each node's fanin per head.
- A2: outside the fault net's fanout cone the faulty state equals the good state. Swapping sa0 for sa1 changes only cone nodes.
- A CPU smoke of 2 training steps per arm on a few v4 graphs, and one decode through `retest_hints`.

## Left to the builder

The module and file names, the message MLP sizes, how levels are cached, the cone restriction in A2, and the launcher layout on juno.

## Calls I made (not decided by the user)

- r3s's five structural features, not the trunk's log-scaled features, so only the encoder changes.
- A matched GIN control trained from scratch, with r3s only as a reference.
- 4 attention heads, query from the receiving node's own input.
- In A2 the fault flags stay in the node features of the faulty forward sweep, and the backward sweep reads them through the faulty state, so A2 equals A plus the good pass and the stuck vector.
- The reading rule above.
