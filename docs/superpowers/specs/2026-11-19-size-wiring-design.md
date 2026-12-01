# Arm S-W: the size encoder with a fault sweep over the view's wiring

Date: 2026-11-19. Status: approved by the user on 2026-11-19 (steps 1 and 2: train at cap 256, then at caps 128, 64 and 32). Builds on arm S (`2026-11-18-size-arm-design.md`).

## Why

After the 11-18 and 11-19 runs, arm S (bounded view) detects 60.4% on the first call on the 603 v5 rows, against 79.4% for arm A (full sweep) and 70.3% for the GIN control G. Stage A did not close the gap (S-AB 58.9%), although S's Stage A heads scored as well as the others (0.864 against the structural rule 0.780). In 92 of the 95 rows that G detects first and S misses, all care inputs sit inside S's view.

S's fault head (`size/fault_head.FaultHead`) is a transformer over the view tokens. Each token carries its fault-free trunk vector, a role (fault, fanin, path, side), its log hop distance and, on the fault token, the stuck value. It never sees which token drives which. To set a side input to the non-controlling value of the gate it feeds, or to justify a value back to the inputs, the head has to know that wiring. Arm A reruns its sweep over the real wires with the fault marked, so the fault information travels along them.

## What changes

One module between the trunk and the fault head (`BoundedViewEncoder(wiring=True)`, flag `--size-wiring`):

1. Gather the view nodes and the edges whose two ends are both in the view (`view_subgraph`). Nothing outside the view enters, so the cost per fault depends on the view size only.
2. Start from the trunk vectors of the view nodes, plus a role embedding and, on the fault tokens, a stuck-value embedding. Edges leaving a fault token get a learned fault-edge vector added to their pin embeddings.
3. Run arm A's attention sweep (`AttentionSweep`) forward in level order, then backward, over that subgraph. Levels are the circuit's levels ranked densely inside the view, so every edge still points to a later step and the number of steps is at most the view size.
4. The result, added to the trunk vector, goes into the unchanged fault head. Nodes outside the view keep their fault-free trunk vectors, as in S.

Everything else is S: the fault-free trunk, the size-free local features, the view (justify rule, side cap 64), the queries reading only view tokens, the losses and the decoder.

## Runs

| Arm | View cap | Host, GPU |
| --- | --- | --- |
| SW256 | 256 (as S) | eng-tamale3 GPU 1 |
| SW128 | 128 | eng-tamale3 GPU 2 |
| SW64 | 64 | eng-tamale3 GPU 3 |
| SW32 | 32 | eng-tamale2 GPU 1 |

Recipe as the scratch arm S: v5 labels, 20,000 steps, batch 64, lr 1e-4, state cells, text weight 1, seed 42, from scratch, no Stage A. Only `--size-wiring` and `--view-cap` change. The side cap stays at 64.

Extra evaluation: the SW256 checkpoint is evaluated with views capped at 128, 64 and 32 without retraining (`MODE=evalcap`, `--view-cap` on `retest_hints` and `reach_by_hops`). Against the arms trained at those caps, this shows what a model trained on near-full views loses when the view truncates, the situation of a large circuit.

Evaluation chain as before: hints on v5 validation, the decoder with 16 attempts on the 603 rows with the fast simulator, reach by hops, the paired comparison with r3s. Then SW256 against S (does wiring help), against A (how much of the S to A gap it closes), and the cap curve.

## Reading the result

- On v5 the cap of 256 rarely binds (median 25 tokens), so SW256 near A means the missing wiring was S's problem. SW256 well under A means the gap sits elsewhere, most likely in the size-free features against A's features divided by circuit size.
- The cap curve (SW256, SW128, SW64, SW32, and SW256 at the smaller caps) is the measurable stand-in for large circuits on v5. The ITC'99 test set (user go 11-19) measures the real thing.

## Code and tests

`atpgllm/graph/size_encoder.py` (`wiring`, `view_subgraph`, `wire_view`), `--size-wiring` in `train_retest`, `override_view_cap` for `retest_hints` and `reach_by_hops`. Tests `tests/graph/test_size_wiring.py`: the subgraph keeps only edges inside the view, reversing the view's edges changes the wiring output, the plain head has no wiring path, the sweep sees exactly the view nodes of a batch, nodes outside the view keep trunk vectors, batch equals single, checkpoint round trip with the cap override, and two CPU training steps.
