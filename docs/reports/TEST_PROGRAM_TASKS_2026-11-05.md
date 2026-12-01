# Test program generation: tasks and notes (2026-11-05)

These are the tasks you asked for since 2026-11-03, with their status, what each produced, and what you need to know or decide. The full design is in `libatpgllm_test-program/docs/proposals/TEST_PROGRAM_GENERATION.md` (Sections 12 and 13 describe what was built). Nothing is committed yet.

## Status at a glance

| # | Task | Status |
|---|------|--------|
| 1 | Branch, plan and design for complete test program generation | Done |
| 2 | Build `dataset-test-program-v1` | Done |
| 3 | Teacher tests with Granite 4.2 30B | Done (the teacher failed) |
| 4 | Resume the reasoning pilot SFT (`go69rrkq`) and its benchmarks | SFT done, benchmarks 3 of 4 done |
| 5 | Student conditioned on the netlist only (`dataset-test-program-v1-netlist`) | Done and audited |
| 6 | Stronger teacher: algorithmic derivations and gpt-oss-120b | Derivations done, gpt-oss now running |
| 7 | rft-STaR order for teacher data (unhinted first) | Gate done: 48% of circuits solved with no hint |
| 8 | Hinted reasoning probe with your new instruction | Done: 26% clean improvements, 41% truncated |
| 9 | Training: SFT warm start, then RFT and GDPO alternating | Launched 20:52 after the full teacher run |

## 1. Branch, plan and design

- **What you asked:** a branch from develop, then a plan and a design for generating a complete test program for a structural netlist. The model writes many vectors at once, scored by fault simulation over stuck-at and transition faults.
- **What was done:** branch `test-program` in both repos (worktrees `libatpgllm_test-program` and `data_preprocessing_test-program`). Your decisions:
  - D1: the dataset name is `dataset-test-program-v1`.
  - D2: transitions are explicit T0/T1 pairs.
  - D3: don't cares (x) are allowed.
  - D4: no length cap. The reward grows the program first, then compacts it.
  - D6: start from the base model, with distillation.
  - D7: keep the best program of the episode.
  - D9: the JSON format.
- **Note:** D5 and D10 to D14 run at the defaults recommended in the design, because they were never answered. They are listed in Section 10 of the design.

## 2. Dataset `dataset-test-program-v1`

- **Result:** 3,281 circuits with no errors, giving 37,443 rows (32,362 train, 2,073 validation, 3,008 test). Each circuit has a TetraMAX reference program, a compact reference, and a random baseline at every length.
- **Note:** this first dataset has rows whose prompt shows a latest program and its report. You ruled that the student must see only the netlist, so training no longer uses those rows directly (see task 5).

## 3. Teacher tests with Granite 4.2 30B

- **Zero shot:** only 18 of 42 programs were valid, and their transition coverage was 48.9% against 57.7% for random programs of the same length.
- **Trace gate:** 27.3% of rows fell back to the template, and the accepted traces leaned on the facts the teacher was given.
- **Conclusion:** Granite 30B is not a strong enough reasoner. That is why you chose algorithmic derivations and gpt-oss-120b (task 6).

## 4. Reasoning pilot (hard-faults branch)

- **The crash:** the SFT run `go69rrkq` died at the end because PEFT loaded every rank's adapter onto `cuda:0`. It was fixed by pinning PEFT's device per rank in `training_code.py` (both branches, uncommitted), and the run finished.
- **Benchmarks:** 250 problems, 16 samples each.

| | Start | Ckpt 10 | Ckpt 20 |
|---|---|---|---|
| Truncated answers | 3.8% | 30.9% | 27.4% |
| No vector produced | 6.1% | 35.6% | 29.4% |
| Detection, easy | 57.3% | 39.8% | 49.3% |
| Detection, hard | 17.8% | 7.1% | 13.0% |

- **Reading:** the gate-by-gate reasoning makes answers too long, so about a quarter of them are cut off before a vector. Checkpoint 20 recovers part of the drop but stays below the start.
- **Checkpoint 30:** paused at 1,280 of 4,000 slots to free the GPUs for the probe. It resumes from where it stopped once the probe finishes.

## 5. Student conditioned on the netlist only

- **Your rule:** the student sees only the netlist, and its reasoning goes from the netlist to the test program. It never mentions a latest program, a report, or kept pairs.
- **What was built:** `dataset-test-program-v1-netlist`. The prompt is the netlist plus "Write a complete test program for this netlist." Each distinct complete program of a circuit becomes one row (about 8 per circuit).
- **Final size:** 21,604 train rows over 2,776 circuits, 1,369 validation rows over 178, and 1,973 test rows over 259.
- **Audit:**
  - No prompt contains a program and no reasoning contains a leak phrase.
  - 3,000 re-derived rows match exactly.
  - At 16,384 tokens, 94.5% to 96.8% of rows fit.
- **Fixes made during the audit:**
  - When a pair is used for a stuck-at fault, the reasoning now names its vector (T0 or T1).
  - The system prompt no longer mentions a report.
  - 272 rows were dropped: circuits whose outputs are tied to constants have nothing to derive, so their reasoning only stated the program.

## 6. Stronger teacher

- **Algorithmic derivations:** done. My code explains every entry of a TetraMAX program from the netlist by simulation, covering the fault, why T0 sets the site, the path in T1, the side inputs, the x bits and the outputs. Every value is computed, so none can be wrong. This is the reasoning in every row of the netlist dataset today.
- **gpt-oss-120b at high effort:** downloaded.
- **The glibc problem:** the first run crashed because vLLM's mixture-of-experts kernels needed a newer glibc than tamale has. You fixed that on the tamale hosts, and gpt-oss now loads and runs on the 4 A100s of eng-tamale2.

## 7. rft-STaR order for teacher data

- **Your rule:** attempt each problem without a hint first, and use a hint only for the problems that fail. That keeps most data free of privileged information.
- **Per circuit, in order:**
  1. 4 attempts from the netlist alone.
  2. If all fail, a hint with the target faults and gates but no bit values.
  3. If that fails, the reference program with its derivation.
  4. If everything fails, the derivation rows.
- **What counts as a success:**
  - a valid program
  - correct outputs
  - better than random at its length on both coverages
  - no value claim that disagrees with simulation
  - no mention of a hint

  The hint is always removed from the stored row.
- **Checker quality:** on 380 rows it gave no false rejections, and it caught 296 of 300 deliberately flipped values.
- **Student side:** the student's RFT round uses the same order.
- **Gate result** (2026-11-05, 17:17 to 19:52): gpt-oss-120b at high effort with a 57,344-token budget, on the 42 training circuits of the sample (`runs/program_teacher/star_gate/`).

| Step | Circuits tried | Solved |
|---|---|---|
| No hint (4 attempts each) | 42 | 20 (48%) |
| Fault and gate hint | 22 | 1 |
| Full hint (explain the reference) | 21 | 20 |
| Derivation rows (fallback) | 1 | n/a |

- **Unhinted programs:** they reach the reference coverage (median difference 0) but are about 40% longer.
- **Why the 168 unhinted attempts failed:**
  - 37 had wrong stated outputs.
  - 26 were no better than random.
  - 23 ran out of tokens.
  - 19 had a wrong bit count or broken JSON.
  - 4 failed the trace checker.
- **The middle hint does almost nothing:** 52 of its 88 attempts ran out of tokens.
- **Full-hint traces cannot be checked:** none of the 20 names an entry by index ("pair 3"), so their stated values cannot be checked against simulation. These are exactly the traces at risk of post-hoc values.

## 8. Hinted reasoning probe (your instruction)

- **Rows:** all 523 hinted rows of `dataset-test-program-v1-sample52-derivation` (49 circuits).
- **Instruction:** the last line is replaced with yours, ending with "Do not use phrases like latest program, as given, the hint."
- **Measured per answer:**
  - mentions of the hint, with the exact words
  - net values that disagree with simulation
  - validity, correctness and TetraMAX coverage
  - whether it improves on the latest program
  - whether it matches the target coverage
  - how many entries it reuses
- **Result** (`runs/program_teacher/hinted_probe/`):
  - 41% of answers ran out of the 24,576-token budget.
  - Of the 277 answers with a program, 86% had correct outputs, 64% improved on the latest program, and 19% still mentioned the hint ("original program", "simulation report", "previous program").
  - 26% of all rows were clean and improved on the latest program.

## 9. Training

- **Built:** SFT warm start, then single-round RFT and GDPO from the netlist. GDPO uses the program reward on TetraMAX.
- **Smoke test:** the whole loop ran end to end on CPU with a small model.
- **On hold:** it waits (`runs/program_v1_tamale2/HOLD`) until you have seen the teacher results, because the SFT data depends on them.

## Your decisions (20:52) and what is running

- **Teacher:** circuits gpt-oss cannot solve unhinted keep their derivation rows, so no hint is ever shown. Solved circuits keep only the teacher's rows.
- **Student RFT:** circuits the policy fails get the derivation row. Circuits it solves keep its own row plus the derivation row.
- **Running on eng-tamale2** (tmux `star_schedule`):
  1. The full teacher on all 2,776 training circuits, writing `dataset-test-program-v1-netlist-star`. It saves every 100 circuits and can be resumed.
  2. Then the hold is released, and SFT warm start on those rows, then RFT and GDPO alternating.
