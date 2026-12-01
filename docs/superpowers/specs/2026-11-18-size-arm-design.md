# Arm S: the bounded-view size encoder under the re-test queries

Date: 2026-11-18. Status: approved by the user on 2026-11-18 ("Bounded view"), to be trained beside the sweep arms G, A and A2 (`2026-11-17-sweep-encoder-design.md`) and compared with them and r3s on the 603 v5 rows and by hop distance only. A separate test set for size invariance is left for later, because these rows cannot show it.

## What it is

1. Trunk, once per circuit and without the fault: arm A's level-order attention sweep, forward then backward, on the gate attributes and six size-free local features (log level, log reverse level, log in and out degree, input and output flags). No feature is divided by a circuit-wide maximum.
2. View, per fault: the size round's bounded view (`size/fovea.build_view`, cap 256 nets, fanin share 0.25, at most 64 side tokens), mapped to the parser's nodes (`size/problem_view`).
3. Fault head, per fault: the size round's transformer (`size/fault_head.FaultHead`, 2 layers) over the view tokens with their roles (fault, fanin, path, side), log hop distance and stuck value, plus four gist tokens from the circuit's cut spectrum.
4. The fault queries and heads of r3s, unchanged, read only the view tokens (`RoleQueryFormer(key_mask=...)`). Pointers outside the view score -1e4. They are left out of the training losses and counted in the evaluation.

Code: `atpgllm/graph/size_encoder.py` (`BoundedViewEncoder`), `--encoder size` in `train_retest`, `view_options(args)` for every loader. Tests: `tests/graph/test_size_arm.py`.

## Two changes to the size round's view, measured on 1,500 v5 validation problems

| | Plain view (size round) | Arm S view |
| --- | --- | --- |
| Fault driver among the tokens | 1,363 (91%) | 1,499 (100%) |
| Care mass inside the view | 70.2% | 94.5% |
| Obs mass inside the view | 84.7% | 99.2% |
| Tokens, median / p90 / max | 15 / 77 / 282 | 25 / 128 / 284 |

1. Alias closure. The net graph folds `assign` aliases into their source net, but the parser keeps an `<ASSIGN>` node and its output port. All 136 misses were faults on such output ports. The token set is now closed forward through `<ASSIGN>` nodes to the output ports they feed, and the parser's own driver of the fault net is a fault token.
2. Justification cones (`build_view(justify=True)`, flag `--view-rule justify`, the default). The plain view keeps a side input as one token, so the inputs that set it cannot be named. Arm S fills the rest of the cap with the side inputs' fanin cones, nearest to the fault first. The inputs of view gates still outside become side tokens. Of the 5.5% of care mass still outside, 5.4 points sit on inputs that cannot reach the fault net or its fanout cone (TetraMAX set them for other faults in the same pattern), and 0.08 points can matter (9 problems, 7 of them with a full view).

`--view-rule cone` keeps the plain view (with the alias closure) if the user wants the size round's rule as it was.

## Training and evaluation

Same as the sweep arms: v5 labels, 20,000 steps, batch 64, lr 1e-4, state cells, text weight 1, seed 42, from scratch, attention heads 4. Then hints for v5 validation, the decoder with 16 attempts on the 603 rows with the fast simulator, accuracy by hop distance, and the paired comparison with r3s run through the same chain on the same host (`runs/sweep_eval/R3S`).

## What this arm can and cannot show

On v5 the cap rarely binds (median 25 tokens), so arm S against arm A tests the size-free features, the fault-free trunk and the fault head, not size. A size test needs larger circuits: the user asked to keep that as a separate test set for later.
