# Sweep Encoder (arms A and A2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A level-order sweep encoder with attention aggregation (arm A) and a good/faulty dual-state variant (arm A2) under the existing fault queries and heads, plus the juno jobs that train G, A and A2 and evaluate them.

**Architecture:** A new `SweepEncoder` returns the same `{"node_embs", "graph_embs"}` dict as `NetlistGraphEncoder`, so `RoleQueryFormer` and every head stay unchanged. One helper builds `RetestGraphModel` from checkpoint args for every loader, and a missing `encoder` key means the GIN encoder. Evaluation reuses `retest_hints`, `hint_arms_eval decoder` and a repo copy of the hop-distance script.

**Tech Stack:** PyTorch 2.9, torch_geometric (`utils.softmax`, `utils.scatter`), Slurm on juno.

**Spec:** `docs/superpowers/specs/2026-11-17-sweep-encoder-design.md`

## Global Constraints

- Branch `sweep-encoder` from `bridges-retest` d05a55d, worktree `libatpgllm_sweep-encoder`. Commit locally, never push.
- No `Co-Authored-By`, Claude or AI lines in commits.
- r3s (`runs/bridges_retest_seq/r3s/best.pt`) must load and decode exactly as before.
- Arm encoder names: `gin` (G), `sweep` (A), `sweep2` (A2). Default heads 4, default rounds 1, node width 256.
- r3s hyperparameters for all arms: 20,000 steps, batch 64, lr 1e-4, `--state-cells`, `--text-weight 1`, `--max-eval 4000`, seed 42, labels `../data/freeset/retest_labels_v5`, from scratch.
- Run all Python with `PYTHONPATH=$PWD` from the worktree root and `/proj/trela/christos/myenv` locally, `/work/cxv200006/myenv` on juno.
- Every created file and directory: group `trela` (locally).

## Review Focus

1. A batch mixing graphs of different depths must give each graph the same vectors it gets alone. Test: `test_batch_equals_single`.
2. A graph with a node that has no fanin besides level 0 (constants, unconnected inputs) must not produce NaN from the softmax. Test: `test_isolated_and_constant_nodes_finite`.
3. A fault on a primary input net (driver at level 0) and a fault on a net that only feeds an output node must inject correctly in A2. Test: `test_dual_fault_on_input_and_output_net`.
4. Old checkpoints whose args lack `encoder`, `sweep_heads` and `sweep_rounds` must load as GIN. Test: `test_args_without_encoder_build_gin`.
5. The multimodal loader handed a sweep checkpoint must stop with a message naming the encoder, not with a state-dict mismatch. Test: `test_multimodal_loader_rejects_sweep`.

---

### Task 1: Arm A encoder

**Files:**
- Create: `atpgllm/graph/sweep_encoder.py`
- Test: `tests/graph/test_sweep_encoder.py`

**Interfaces:**
- Consumes: `levelize(edge_index, num_nodes) -> (level, rlevel)` from `atpgllm/graph/size/trunk.py`. `AttributeDecompositionEncoder.from_vocab(vocab, per_attr_dim=16, structural_dim=NUM_STRUCTURAL_FEATURES, hidden_dim=128, out_dim=dim)` as in `NetlistGraphEncoder`.
- Produces: `class SweepEncoder(nn.Module)` with `__init__(self, vocab: GateAttributeVocab, node_dim: int = 256, heads: int = 4, rounds: int = 1, dual: bool = False)` and `forward(self, data) -> Dict[str, Tensor]` returning `node_embs [N, node_dim]`, `graph_embs [B, 4 * node_dim]` (mean, max, sum, min pools), `fwd [N, node_dim]`, `bwd [N, node_dim]`. Attributes `out_dim = node_dim`, `graph_dim = 4 * node_dim`. Levels come from `data.level`/`data.rlevel` when present, otherwise from `levelize(data.edge_index, data.num_nodes)`.

- [ ] **Step 1: Write the failing tests** in `tests/graph/test_sweep_encoder.py`, using a hand-built PyG graph (chain of 10 cells plus one side input) and the vocabulary from `DEFAULT_SIM_CONFIG`:
  - `test_shapes`: `node_embs.shape == (N, 256)`, `graph_embs.shape == (1, 1024)`.
  - `test_forward_reaches_any_depth`: changing the `gate_attrs` of node 0 changes `fwd` of the last chain node (10 levels away, more than 6) and leaves `fwd` of the side input unchanged.
  - `test_backward_reaches_any_depth`: changing the last node's attrs changes `bwd` of node 0.
  - `test_attention_sums_to_one`: `SweepEncoder.last_attention` (per direction, `[E, heads]`) summed per receiving node equals 1 within 1e-5.
  - `test_batch_equals_single`: the chain graph and a 3-node graph batched together give the same `node_embs` per graph as each alone (atol 1e-5, eval mode).
  - `test_isolated_and_constant_nodes_finite`: a graph with a `<CONST0>` node and an unconnected input gives finite outputs.
  - `test_fault_flags_change_output`: setting `fault_feats[k, 0] = 1` on a middle node changes `node_embs` of nodes more than 6 hops away.
- [ ] **Step 2:** `PYTHONPATH=$PWD python -m pytest tests/graph/test_sweep_encoder.py -q` fails with `ModuleNotFoundError: atpgllm.graph.sweep_encoder`.
- [ ] **Step 3: Implement `SweepEncoder`.** Node input `x = attr(gate_attrs, structural_feats, fault_feats)`. Edge vector `e = driver_pin_emb + sink_pin_emb + fault_edge * fault_edge_emb`. One `AttentionSweep(dim, heads)` per direction, holding message MLP `Linear(2d, d) + GELU` (residual `m = h_src + mlp([h_src, e])`), per-head `Wq, Wk, Wv` as `Linear(d, d)` split into `heads`, `Wo: Linear(d, d)`, `LayerNorm(d)`, `GRUCell(d, d)` with `bias_hh[d:2d] = 2.0`. Per level: messages for the level's edges, `score = (q[dst] * k).sum(-1) / sqrt(d / heads)`, `a = torch_geometric.utils.softmax(score, dst_local)`, `agg = LayerNorm(Wo(scatter(a * v, dst_local, reduce="sum")))`, `h_new = cell(x[nodes], agg)`. Level-0 nodes: `cell(x, 0)`. Reuse the trunk's sort-once level batching. Backward: same over `(dst, src)` with `rlevel`, the forward state as input and query. Rounds: repeat forward then backward, round r > 1 taking the last output as `x`. Output `Linear(2d, d) + LayerNorm` on `[fwd, bwd]`.
- [ ] **Step 4:** the tests pass.
- [ ] **Step 5: Commit** `atpgllm/graph/sweep_encoder.py tests/graph/test_sweep_encoder.py` with message "Sweep encoder (arm A): level-order attention sweep under the fault queries".

### Task 2: Arm A2 dual state

**Files:**
- Modify: `atpgllm/graph/sweep_encoder.py`
- Test: `tests/graph/test_sweep_encoder.py`

**Interfaces:**
- Consumes: Task 1's `SweepEncoder`.
- Produces: with `dual=True`, `forward` also returns `fwd_good [N, d]` and `fwd_faulty [N, d]`. New parameter `stuck_emb: nn.Embedding(2, d)`. Helper `fanout_cone(edge_index, num_nodes, sources: Tensor) -> BoolTensor[N]` (nodes reachable forward from the readers of the fault net, sources included).

- [ ] **Step 1: Write the failing tests:**
  - `test_dual_outside_cone_equal`: on a graph whose fault net feeds half the circuit, `fwd_faulty == fwd_good` on every node outside `fanout_cone` (exact).
  - `test_dual_stuck_value_changes_cone_only`: sa0 versus sa1 (flip `fault_feats` columns 3 and 4) changes `fwd_faulty` on cone nodes and not elsewhere.
  - `test_dual_good_ignores_fault`: moving the fault to another net leaves `fwd_good` unchanged.
  - `test_dual_fault_on_input_and_output_net`: a fault on a primary-input net and on a net read only by an output node both give finite outputs and a non-empty cone.
- [ ] **Step 2:** they fail (`fwd_good` missing).
- [ ] **Step 3: Implement.** Good forward sweep with `fault_feats` and `fault_edge` zeroed in the node and edge inputs. Faulty forward sweep: same weights, real flags, and on edges with `fault_edge == 1` the source state is replaced by `stuck_emb[stuck]` (stuck from `fault_feats[:, 4]` of the edge's driver). Then `fwd_faulty = where(cone, faulty, good)`. Backward input: `Linear(3d, d)` on `[good, faulty, faulty - good]`, then the backward sweep. Output as in Task 1 on `[fwd_faulty, bwd]`.
- [ ] **Step 4:** all `test_sweep_encoder.py` tests pass.
- [ ] **Step 5: Commit** with message "Sweep encoder (arm A2): good and faulty forward states".

### Task 3: Model wiring and loaders

**Files:**
- Modify: `atpgllm/graph/scripts/train_retest.py` (`RetestGraphModel`, argument parser, model construction)
- Modify: `atpgllm/graph/scripts/retest_hints.py:84-95` (`load_graph_model`)
- Modify: `atpgllm/graph/scripts/retest_graph_only.py:81`, `scripts/eval/retest_r6.py:394`, and any other `RetestGraphModel(` call (`grep -rn "RetestGraphModel(" atpgllm scripts`)
- Modify: `atpgllm/multimodal/loading.py` near line 104
- Test: `tests/graph/test_retest_sweep_wiring.py`

**Interfaces:**
- Consumes: `SweepEncoder` (Tasks 1, 2).
- Produces: `RetestGraphModel.__init__(..., encoder: str = "gin", sweep_heads: int = 4, sweep_rounds: int = 1)`. `build_model_from_args(vocab, args: Mapping, text_dim: Optional[int] = None) -> RetestGraphModel` in `train_retest.py`, reading `args.get("encoder", "gin")`, `args.get("sweep_heads", 4)`, `args.get("sweep_rounds", 1)`. CLI flags `--encoder {gin,sweep,sweep2}`, `--sweep-heads`, `--sweep-rounds`.

- [ ] **Step 1: Write the failing tests:**
  - `test_args_without_encoder_build_gin`: `build_model_from_args(vocab, r3s_args_without_new_keys)` has `isinstance(model.encoder, NetlistGraphEncoder)`.
  - `test_r3s_state_dict_loads` (skipped when `runs/bridges_retest_seq/r3s/best.pt` is absent): `load_graph_model` on r3s returns care for `branchop[1]` of branch_control sa0 n15 equal to 0.990 at 3 decimals.
  - `test_sweep_checkpoint_roundtrip`: save `{"model", "args": {..., "encoder": "sweep2"}, "vocab"}` to `tmp_path`, `load_graph_model` returns a model whose `encoder` is a `SweepEncoder` with `dual=True` and identical outputs.
  - `test_multimodal_loader_rejects_sweep`: the multimodal graph loader given that checkpoint raises `ValueError` whose message contains `"sweep2"`.
  - `test_train_two_steps_each_encoder` (CPU, parametrized over `gin`, `sweep`, `sweep2`): `train_retest.main()` with `--labels ../data/freeset/retest_labels_v4 --train-split validation --eval-split validation --max-train 16 --max-eval 8 --steps 2 --batch-size 4 --eval-every 2 --node-dim 32 --gin-layers 2 --q-hidden 32 --q-layers 2 --encoder <e>` writes `best.pt` whose `args["encoder"] == e` (skipped when the v4 labels are absent).
- [ ] **Step 2:** they fail.
- [ ] **Step 3: Implement.** `RetestGraphModel` picks `NetlistGraphEncoder` or `SweepEncoder(vocab, node_dim, heads=sweep_heads, rounds=sweep_rounds, dual=(encoder == "sweep2"))`. Every loader calls `build_model_from_args`. The multimodal loader raises `ValueError(f"graph checkpoint uses encoder {name!r}; the multimodal stack supports only 'gin'")`.
- [ ] **Step 4:** the new tests and the full `tests/unit tests/graph` suite pass (488 before this branch).
- [ ] **Step 5: Commit** with message "Graph model: --encoder gin|sweep|sweep2, one builder for every loader".

### Task 4: Evaluation scripts

**Files:**
- Create: `scripts/eval/reach_by_hops.py` (from the session's `depth_reach.py`)
- Create: `scripts/eval/compare_decoders.py`
- Test: `tests/unit/test_reach_compare.py`

**Interfaces:**
- Produces: `reach_by_hops.py <checkpoint> <labels_dir> --split validation --every 3 --out <json> [--per-problem <jsonl>]`, JSON with `value`, `care` (recall, precision, false_positive_rate, base_rate), `obs`, `problem`, and per-problem rows `{netlist_key, fault, max_care_hops}`. Functions `hops_from(sources, edge_index, n) -> List[int]` and `bucket(d) -> str`.
- Produces: `compare_decoders.py --base <decoder.jsonl dir> --arm <dir> [--per-problem <jsonl>] --attempts 1 3 8 16 --out <json>`: detection within each k for both, paired difference with a 95% bootstrap interval over circuits (1,000 resamples, seed 0), split by `kind` and by `max_care_hops <= 6` versus `> 6`.

- [ ] **Step 1: Write the failing tests:** `test_hops_from_undirected` (a 4-node chain gives [0, 1, 2, 3] from node 0 and treats edges both ways), `test_bucket` (0→"0", 9→"9-12", 13→"13+", -1→"unreached"), `test_compare_paired_identical` (an arm identical to the base gives difference 0 with interval [0, 0]).
- [ ] **Step 2:** they fail. **Step 3:** implement. **Step 4:** they pass.
- [ ] **Step 5: Commit** with message "Eval: accuracy by hop distance and paired decoder comparison".

### Task 5: Juno launcher and runs

**Files:**
- Create: `scripts/train/juno_sweep_encoder.sbatch`

**Interfaces:**
- Consumes: Tasks 3 and 4, `scripts/train/juno_retest_seq_hints.sbatch` (`CHECKPOINT`, `OUT`, `SPLITS`), `scripts/eval/juno_hint_arms_eval.sbatch` (`STEP=decoder`, `OUT`, `HINTS`, `ATTEMPTS`, `SIM=fast`).
- Produces: `ARM=G|A|A2 sbatch scripts/train/juno_sweep_encoder.sbatch` (h200, 1 GPU, 8 CPUs, 160G, 2 days): a 2-step smoke on the validation split, then the full run into `runs/sweep_encoder/<ARM>`. ARM maps to `--encoder gin|sweep|sweep2`.

- [ ] **Step 1:** write the launcher on the pattern of `juno_bridges_retest_seq.sbatch` (venv, `PYTHONPATH`, `FAULT_SIM_BACKEND=fast`, `DATA_PREPROCESSING_ROOT=/work/cxv200006/transformers_atpg/data_preprocessing_seq-v5`, `PYG_HOME` per job, PROVENANCE line).
- [ ] **Step 2:** local CPU check: `bash -n` on the launcher, then the Task 3 two-step test for each encoder.
- [ ] **Step 3:** stage the tree on juno: `rsync` the worktree (no `.git`, no `runs`) to `/work/cxv200006/atpg_sweep/libatpgllm`, write `PROVENANCE.txt` (branch, commit, date), symlink `/work/cxv200006/atpg_sweep/data -> /work/cxv200006/atpg_retest_seq/data`, copy `runs/hint_arms_eval/rows.jsonl` from `atpg_retest_seq/libatpgllm` into `runs/sweep_eval/<ARM>/rows.jsonl` for each arm.
- [ ] **Step 4:** submit a GPU smoke (`STEPS_SMOKE_ONLY=1`), check it prints the smoke-passed line for all three encoders, and measure seconds per step for A2 on full batches (stop after 50 steps). If 20,000 steps would exceed 2 days, report to the user before the full runs.
- [ ] **Step 5:** submit G, A, A2 full runs. For each, chain with `afterany` plus a `best.pt` check: hints (`SPLITS=validation`, `CHECKPOINT=runs/sweep_encoder/<ARM>/best.pt`, `OUT=runs/sweep_encoder/<ARM>/hints`, normal partition, 32 CPUs), then decoder (`STEP=decoder SIM=fast ATTEMPTS=16 OUT=runs/sweep_eval/<ARM> HINTS=runs/sweep_encoder/<ARM>/hints`) and `reach_by_hops.py` on v5 validation.
- [ ] **Step 6:** Notion Experiment runs rows for each job chain (notion-runs skill), filed under the graph model workflow.
- [ ] **Step 7: Commit** the launcher with message "Juno launcher for the sweep encoder arms".
