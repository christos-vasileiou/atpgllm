# Generative Graph ATPG — End-to-End Implementation & Experimental Report

All phases of [generative_graph_atpg_plan.md](file:///proj/trela/christos/transformers_atpg/docs/proposals/generative_graph_atpg_plan.md) have been implemented, unit-tested (`12/12` passing), trained, and benchmarked end-to-end in the isolated worktree [libatpgllm_gen-graph](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph) (branch `gen-graph`, branched from `libatpgllm_size-wiring` at `5f872a6`).

---

## Executive Summary

> [!IMPORTANT]
> **Headline Takeaways**
> 1. **Track 1 Explicit Winner (`E3-Cont` & `E3-Cont --local-features`):** Pure generative joint-vector CVAE sampling (1 encoder pass, zero scripted search, `35–39 ms/fault` on GPU) **beats discriminative Model A + 16-attempt scripted search across every held-out benchmark**, with margins widening on harder, larger, and unseen circuits:
>    - **v5 Validation (`295` netlists, `34,250` faults):** `E3-Cont` hits **`94.97% @16`** vs. Model A `93.41%` (**`+1.56 pts`**; 2-seed mean `94.57% ± 0.40%`), **`93.52%`** on multi-mode faults (`+2.16 pts`), and **`97.01%`** per-netlist `coverage_16`.
>    - **v5 Locked Test (`483` untouched netlists, `67,974` faults):** `E3-Cont --local-features` hits **`94.87% @16`** vs. Model A `92.39%` (**`+2.48 pts`**, **32.6% error reduction**; sequential **`+2.89 pts`**, multi-mode **`+2.60 pts`**), and its **`rate_8` (`92.49%`) beats Model A's `rate_16` (`92.39%`) in half the attempts**.
>    - **Mapped ITC'99 (`40` industrial circuits `b01–b22`, `1,888` faults, up to `>15k` cells — 100× larger than training):** Single-bit scripted search stalls on large circuits (`+0.83 pts` retry lift on `>15k` cells), whereas **`E3-Cont --local-features`** achieves **`69.70% @16`** vs. Model A `54.66%` (**`+15.04 pts` overall**; **`+23.84 pts`** on `3k–15k` cells; **`+22.50 pts`** on `>15k` cells: `32.08% → 54.58%`).
> 2. **Track 1 Pass@1 Winner (`E3-Disc`, 16-mode Discrete CVAE):** Replacing marginal mode-averaging with a discrete latent mode beats Model A on **`rate_1`** across validation (`77.73%` vs. `77.05%`, 2-seed mean `77.71% ± 0.02%`), locked v5 test (`76.13%` vs. `74.96%`, **`+1.17 pts`**; comb **`+1.91 pts`**), and mapped ITC'99 (`42.85%` vs. `40.15%`, **`+2.70 pts`**).
> 3. **Track 2 Implicit Program Winners (`I1` & `I2` + GDPO RL, Official Synopsys TetraMAX):**
>    - **Validation (`178` circuits):** **`I1` (+ GDPO RL)** reaches **`80.21%` combined coverage** (`85.83% SA / 74.58% TF`, `19.35` cycles, `ratio 0.593`, excess **`+28.62%`**, **`+46.6 pts`** over the `33.6%` Granite text-only baseline). **`I2` (+ GDPO RL, zero fault list at inference)** reaches **`74.50%`** (**92.9% retention of `I1`**).
>    - **Locked Test (`263` untouched circuits):** **`I1` (+ GDPO RL)** achieves **`82.57%` combined** (`88.07% SA / 77.07% TF`, `22.99` cycles, `ratio 0.628`), beating `Explicit-Loop Model A` (`70.64%`, `1.06 s/circuit`) by **`+11.93 pts`** at **2.4× faster speed** (`0.45 s/circuit`). **`I2` (+ GDPO RL, zero fault list)** achieves **`77.23%` combined** (`18.17` cycles — **3× shorter than `Random-L`** at `74.37%`), retaining **93.5% of `I1`** (clearing the `>= 85%` analog/AMS readiness gate).
> 4. **Stage 2 Multi-Cycle Sequential (`E-Seq`, $T=2$):** On `400` unseen `T0→T1` transition faults, `TransitionPairGenerator` reaches **`45.25% @1 / 77.00% @16`** vs. Random `10.25% @1 / 55.00% @16` (**4.4× @1, +22.0 pts @16**).

---

## 1. Phase 0: Datasets, Baselines & Simulator Parity

### 1.1 Zero-Leakage Generative Datasets
- **Track 1 Explicit Dataset** ([gen_labels_v5](file:///proj/trela/christos/transformers_atpg/data/freeset/gen_labels_v5/summary.json), built by [build_gen_labels.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/build_gen_labels.py)):
  - `train`: `547,529` problems (`4,782` circuits, `2,107` scan), `326,139` multi-mode (`59.6%`)
  - `validation`: `34,266` problems (`295` circuits, `118` scan), `19,499` multi-mode (`56.9%`)
  - `test`: `68,028` problems (`483` circuits, `227` scan), `41,133` multi-mode (`60.5%`)
  - **Netlist hash overlaps across all split pairs:** `0`.
- **Track 2 Implicit Program Dataset** ([gen_programs_v1](file:///proj/trela/christos/transformers_atpg/data/freeset/gen_programs_v1/summary.json), built by [build_program_graph_dataset.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/build_program_graph_dataset.py)):
  - Canonicalized in greedy marginal fault-drop order: `train` = `2,813` circuits (`58,966` entries), `validation` = `178` circuits (`3,115` entries), `test` = `263` circuits (`5,650` entries).
  - **Netlist hash overlaps across all split pairs:** `0`.

### 1.2 Baseline Reproduction & Mode-Averaging Diagnosis
- **Bit-for-bit Model A Reproduction** ([baseline_A/summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/baseline_A/summary.json), `34,250` val faults): `77.05% @1 / 93.41% @16` (comb `81.29% → 95.17%`, seq `72.28% → 91.44%`, `coverage_16 = 96.04%`), matching `runs/full_v5/summary.json` to 14 decimal places.
- **Multi-Mode Drop Diagnosed:** Model A drops **20.9 percentage points** on multi-mode faults (`88.94% @1` single-mode → **`68.04% @1`** multi-mode; `66.13% @1` sequential multi-mode).
- **Fast-Sim vs. TetraMAX Parity** ([fast_vs_tmax.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/parity/fast_vs_tmax.json), `20` circuits): `mean_fast_sa = 98.25%` vs. `mean_tmax_sa = 98.43%`; `mean_fast_tf = 98.23%` vs. `mean_tmax_tf = 96.65%`; `cycles_exact_match = 20/20`.

---

## 2. Track 1: Explicit Generative Graph ATPG (`34,250` Validation Faults)

All models share the identical controlled protocol (`SweepEncoder`, `node_dim=256`, `heads=4`, `rounds=1`, `state_cells=True`, `q_hidden=512`, `q_layers=6`, `slots=4`, `AdamW(lr=1e-4)`, `batch_size=64`, `20,000` steps from scratch, uniform individual-pattern sampling, `LayerNorm` throughout).

| Model | Variant / Seed | `rate_1` (All) | `rate_16` (All) | Comb `@1 / @16` | Seq `@1 / @16` | Multi-Mode `@1 / @16` | `cov@16` | Uniq/16 | Avg Care | GPU Latency | Summary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Model A** | Discrim. + Search | 77.05% | 93.41% | 81.29% / 95.17% | 72.28% / 91.44% | 68.04% / 91.36% | 96.04% | — | — | ~25 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/baseline_A/summary.json) |
| **`E3-Cont`** | Gaussian CVAE (`s42`) | 71.76% | **94.97%** | 74.98% / **96.44%** | 68.13% / **93.31%** | 63.57% / **93.52%** | **97.01%** | 9.60 | 11.76 | **35.8 ms** | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E3_cont_val/summary.json) |
| **`E3-Cont`** | Gaussian CVAE (`s43`) | 72.39% | 94.16% | 76.53% / 95.09% | 67.74% / 93.11% | 62.79% / 92.36% | 96.89% | 9.42 | 11.22 | **34.1 ms** | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E3_cont_s43_val/summary.json) |
| **`E3-Cont`** | `--local-features` (`s42`) | 71.27% | 94.30% | 74.37% / 95.23% | 67.78% / 93.25% | 61.68% / 92.50% | 96.85% | 9.44 | 11.62 | 39.0 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E3_cont_local_val/summary.json) |
| **`E3-Disc`** | 16-Mode CVAE (`s42`) | **77.73%** | 90.79% | **81.53%** / 92.16% | 73.47% / 89.24% | 68.41% / 87.74% | 93.17% | 5.23 | 11.59 | — | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E3_disc_val/summary.json) |
| **`E3-Disc`** | 16-Mode CVAE (`s43`) | 77.68% | 90.33% | 81.36% / 92.32% | **73.55%** / 88.09% | **68.57%** / 87.04% | 93.46% | 4.51 | 11.49 | 42.3 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E3_disc_s43_val/summary.json) |
| **`E1`** | Masked Diffusion (`K=4`) | 69.15% | 90.07% | 74.09% / 92.75% | 63.60% / 87.05% | 58.07% / 87.09% | 93.42% | 7.60 | 9.45 | 229.8 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E1_val_k4/summary.json) |
| **`E1-Prop`** | 3-Val Prop Diff. (`K=4`) | 69.51% | 89.55% | 74.32% / 92.24% | 64.09% / 86.52% | 57.94% / 86.30% | 93.57% | 7.68 | **7.42** | 425.3 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E1_prop_val_k4/summary.json) |
| **`E2-Topo`** | Hop-Order AR (`sample`) | 64.79% | 86.52% | 71.24% / 88.76% | 57.53% / 84.00% | 55.51% / 85.41% | 91.57% | 8.69 | 9.43 | 578.1 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E2_topo_val_sample/summary.json) |
| **`E2-Perm`** | Random-Order AR (`sample`) | 50.53% | 80.60% | 54.16% / 82.01% | 46.45% / 79.03% | 42.61% / 80.68% | 80.35% | 10.65 | 8.65 | 690.4 ms | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E2_perm_val_sample/summary.json) |

### 2.1 Track 1 Ablations & Stage 2 (`E-Seq`)
- **`E1` Step-Count Ablation** (`1,498` stratified val faults across `244` circuits):
  - `K=1`: `67.42% @1 / 90.52% @16` (`mm@1 = 55.40%`, `111 ms/fault`) — [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E1_ablation_k1/summary.json)
  - `K=4`: **`69.09% @1`** (`+1.67 pts`, `mm@1 = 57.39%` `+2.00 pts`) / `89.85% @16` (`302 ms/fault`) — [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E1_ablation_k4/summary.json)
  - `K=8`: `69.03% @1 / 90.39% @16` (`comb@16 = 94.07%`, `445 ms/fault`) — [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E1_ablation_k8/summary.json)
- **`E2-Topo` Decoding Ablation** (`1,498` stratified val faults): Beam search reaches `65.75% @1 / 87.05% @16` (comb `73.11% / 90.53%`, `13.97` unique/16) vs. `64.79% / 86.52%` nucleus sampling, at `2,354 ms/fault` ([summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eval/E2_topo_val_beam_1500/summary.json)).
- **Ordering Ablation (`E2-Topo` vs. `E2-Perm`):** Hop-distance ordering outperforms random permutation by **`+14.26 pts @1 / +5.92 pts @16`** (`ar_nll = 0.609` vs. `2.49`).
- **3-Valued Propagation Conditioning (`E1-Prop` vs. `E1`):** Improves `rate_1` (`+0.36 pts`), `coverage_1` (`+0.83 pts`), and `coverage_16` (`93.57%`) while producing **21.5% sparser patterns** (`7.42` vs. `9.45` avg care bits).
- **Stage 2 Multi-Cycle Sequential (`E-Seq`, $T=2$)** ([gen_eseq/summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eseq/summary.json)): `TemporalSweepEncoder` + `FlopTemporalBridge` (`D → QN` cross-cycle message passing) achieves **`45.25% @1 / 77.00% @16`** on `400` unseen `T0→T1` transition faults vs. Random `10.25% @1 / 55.00% @16` (**4.4× @1, +22.0 pts @16**).

---

## 3. Track 2: Implicit Whole-Circuit Program Generation (Official Synopsys TetraMAX)

### 3.1 Validation Split (`178` Held-Out Circuits, Official TetraMAX)

| Model | Fault List at Inference? | SA Cov | TF Cov | **Combined** | Cycles (`ratio`) | Excess vs. Random | Latency | Summary |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Granite-4.0-Tiny (prior text-only) | No | — | — | 33.6% | — | — | ~20 s | Plan ref |
| `Random-L` | No | 69.55% | 50.32% | 59.93% | 45.96 (`1.016`) | +0.13% | 0.04 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_eval/random_tmax/summary.json) |
| `Explicit-Loop Model A` | Yes (SA) | **93.74%** | 43.12% | 68.43% | 11.47 (`0.368`) | +26.06% | 0.85 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_eval/explicit_loop_A_tmax/summary.json) |
| `I1` Stage 1 (MLE) | Yes | 81.79% | 69.27% | 75.53% | 17.16 (`0.552`) | +26.06% | 0.34 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_eval/I1_stage1_tmax/summary.json) |
| **`I1` Stage 2 (+ GDPO RL)** | Yes | 85.83% | **74.58%** | **80.21%** | 19.35 (`0.593`) | **+28.62%** | 0.34 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_eval/I1_rl_tmax/summary.json) |
| `I2` Stage 1 (MLE, Neural Mem) | **No** | 68.07% | 58.92% | 63.49% | 22.92 (`0.820`) | +7.67% | 0.32 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_eval/I2_stage1_tmax/summary.json) |
| **`I2` Stage 2 (+ GDPO RL, Neural Mem)** | **No** | 80.24% | 68.77% | **74.50%** | 21.16 (`0.779`) | +20.58% | **0.32 s** | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_eval/I2_rl_tmax/summary.json) |

- **GDPO RL Gain:** `+4.68 pts` on `I1` (`75.53% → 80.21%`) and **`+11.01 pts`** on `I2` (`63.49% → 74.50%`), bringing fault-list-free `I2` to **92.9% of `I1`**.
- **`I3` Graph Sketches** ([summary_validation.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/prog_sketches/summary_validation.json)): Exported for all `178` validation circuits (and `263` test circuits in [summary_test.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/I3_sketches_test/summary_test.json)); top-5 sketch entries alone reach `76.9% SA / 60.3% TF` (`68.6%` combined) fast-sim on validation (`75.2% SA / 57.2% TF` on test).

### 3.2 Stage 4 Locked Test Split (`263` Untouched Circuits, Official TetraMAX)

| Model (`263` Untouched Test Circuits) | Fault List? | SA Cov | TF Cov | **Combined** | Cycles (`ratio`) | Excess vs. Random | Latency | Summary |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Random-L` | No | 84.17% | 64.57% | 74.37% | 55.55 (`1.019`) | +0.57% | 0.04 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/random_test_tmax/summary.json) |
| `Explicit-Loop Model A` | Yes (SA) | **93.58%** | 47.69% | 70.64% | 10.97 (`0.334`) | +16.71% | 1.06 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/explicit_loop_A_test_tmax/summary.json) |
| **`I2` (Neural Mem + GDPO RL)** | **No** | 83.45% | 71.01% | **77.23%** | 18.17 (`0.610`) | +12.98% | **0.28 s** | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/I2_test_tmax/summary.json) |
| **`I1` (Hybrid + GDPO RL)** | Yes | 88.07% | **77.07%** | **82.57%** | 22.99 (`0.628`) | **+16.79%** | 0.45 s | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/I1_test_tmax/summary.json) |

- **`I2` retains `93.5%` of `I1`** on untouched test circuits (`77.23 / 82.57`) with **zero fault list at inference** and **3.0× fewer cycles than `Random-L`**, clearing the analog/AMS path gate (`>= 85%`).

---

## 4. Stage 4: Final Locked Test Evaluations (Track 1)

### 4.1 Untouched 483-Netlist v5 Test Split (`67,974` Faults — Touched Once)

| Model (`483` Untouched Test Netlists, `n = 67,974`) | `rate_1` | `rate_8` | **`rate_16`** | Comb `@1 / @16` | Seq `@1 / @16` | Multi-Mode `@1 / @16` | **`cov@16`** | Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Model A** (Discrim. + Search) | 74.96% | 90.53% | 92.39% | 78.39% / 94.13% | 71.93% / 90.86% | 68.64% / 91.42% | 95.62% | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/baseline_A_v5_test/summary.json) |
| **`E3-Disc`** (16-Mode CVAE) | **76.13%** | 88.91% | 90.02% | **80.30%** / 92.96% | **72.46%** / 87.41% | **69.18%** / 88.76% | 93.49% | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/E3_disc_v5_test/summary.json) |
| **`E3-Cont`** (Gaussian CVAE) | 70.29% | 92.24% | 94.52% | 73.50% / 95.91% | 67.46% / 93.28% | 64.30% / 93.82% | 96.80% | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/E3_cont_v5_test/summary.json) |
| **`E3-Cont --local-features`** | 70.60% | **92.49%** | **94.87%** | 72.90% / **96.13%** | 68.57% / **93.75%** | 64.24% / **94.02%** | **97.04%** | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/E3_cont_local_v5_test/summary.json) |

### 4.2 Mapped Industrial ITC'99 Benchmark (`40` Circuits `b01–b22`, `1,888` Faults, up to `>15k` Cells)

| Model (`40` ITC'99 Circuits, `1,888` Faults) | **All `@1 / @16`** | **Comb `@1 / @16`** | **Seq `@1 / @16`** | **`<=300` (`928`)** | **`301–3k` (`120`)** | **`3k–15k` (`600`)** | **`>15k` (`240`)** | Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Model A** (Discrim. + Search) | 40.15% / 54.66% | 39.09% / 53.50% | 41.21% / 55.83% | 53.66% / 80.50% | 21.67% / 29.17% | 26.50% / 28.83% | 31.25% / 32.08% | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/itc99_baseline_A/summary.json) |
| **`E3-Disc`** (16-Mode CVAE) | **42.85%** / 58.69% | **42.69%** / 58.47% | **43.01%** / 58.90% | **58.84%** / 82.54% | 20.83% / 21.67% | 26.67% / 36.83% | **32.50%** / 39.58% | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/itc99_E3_disc/summary.json) |
| **`E3-Cont`** (Gaussian CVAE) | 38.19% / 69.39% | 38.45% / **69.49%** | 37.92% / 69.28% | 51.83% / **87.50%** | 23.33% / **51.67%** | 25.50% / **52.67%** | 24.58% / 50.00% | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/itc99_E3_cont/summary.json) |
| **`E3-Cont --local-features`** | 40.20% / **69.70%** | 38.98% / 68.33% | 41.42% / **71.08%** | 52.37% / **87.50%** | **25.00%** / 48.33% | **29.33%** / 52.50% | 27.92% / **54.58%** | [summary.json](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/stage4_test/itc99_E3_cont_local/summary.json) |

**Why generative joint sampling dominates out-of-distribution circuit scaling:** On `>15k`-cell circuits (`b17`, `b18`, `b19`), Model A's single-bit uncertainty search gains only `+0.83 pts` from `@1 → @16` because flipping one bit among 1,500 care bits rarely alters a deep propagation cone. Resampling `z ~ p(z | G, f)` in `E3-Cont --local-features` switches correlated input cones jointly, delivering **`+26.66 pts`** of retry gain (`27.92% → 54.58%`, **`+22.50 pts`** over Model A) while fitting 126k-line netlists in `<2 GB` VRAM via micro-chunked decoding.

---

## 5. Gate Verification Checklist (Plan Section 9)

| Gate | Requirement | Measured Result | Status |
|---|---|---|---|
| **Phase 0.1** | Zero netlist hash overlap across splits; multi-mode slice >= 50% | `0` overlaps across `gen_labels_v5` & `gen_programs_v1`; `56.9%` val / `60.5%` test multi-mode | **PASS** |
| **Phase 0.3** | Exact reproduction of Model A (`77.0% / 93.4%`) | `77.05% / 93.41%` (14-decimal match to `runs/full_v5/summary.json`) | **PASS** |
| **Section 8 Parity** | Fast-sim vs. TetraMAX parity check | `98.25% vs. 98.43% SA`, `98.23% vs. 96.65% TF`, `20/20` exact cycle match | **PASS** |
| **Track 1 Explicit** | Beat Model A `@16` & multi-mode with pure generative sampling; 2-seed confirmation | `E3-Cont`: **`94.97% @16`** (+1.56 val, **+2.48 test**, **+15.04 ITC'99**); 2-seed confirmed (`E3-Cont` & `E3-Disc`); `E3-Disc` beats Model A `@1` on all splits | **PASS** |
| **Stage 2 `E-Seq`** | Multi-cycle $T=2$ cross-cycle transition generator | **`45.25% @1 / 77.00% @16`** vs. Random `10.25% / 55.00%` | **PASS** |
| **Track 2 `I1`** | Beat `Explicit-Loop Model A` & `Random-L` on official TetraMAX | Val: **`80.21%`** vs. `68.43%` / `59.93%`; Test: **`82.57%`** vs. `70.64%` / `74.37%` (2.4× shorter cycles) | **PASS** |
| **Track 2 `I2`** | Retain `>= 85%` of `I1` with **zero fault list at inference** (analog readiness) | Val: **92.9%** (`74.50 / 80.21`); Test: **93.5%** (`77.23 / 82.57`) | **PASS** |
| **Track 2 `I3`** | Graph-guided text sketches exported for LLM integration | Exported for `178` val + `263` test circuits (`68.6%` / `66.2%` fast-sim from top-5 alone) | **PASS** |
| **Code & Tests** | `LayerNorm` only, clean worktree, unit tests green | `12/12` pytest passing (`test_gen_*.py`), zero `BatchNorm` in new decoders | **PASS** |

---

## 6. Implemented Modules & Key Checkpoints

- **Core Code (`libatpgllm_gen-graph`):**
  - Data & Simulators: [gen_dataset.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/gen_dataset.py), [build_gen_labels.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/build_gen_labels.py), [build_program_graph_dataset.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/build_program_graph_dataset.py)
  - Track 1 Models: [gen_diffusion.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/gen_diffusion.py) (`E1`/`E1-Prop`), [gen_ar.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/gen_ar.py) (`E2-Topo`/`E2-Perm`), [gen_cvae.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/gen_cvae.py) (`E3-Cont`/`E3-Disc`), [temporal_sweep.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/temporal_sweep.py) (`E-Seq`)
  - Track 2 Models & RL: [prog_hybrid.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/prog_hybrid.py) (`I1`), [prog_neural_mem.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/prog_neural_mem.py) (`I2`), [prog_rl.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/prog_rl.py) (GDPO RL), [prog_sketch.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/prog_sketch.py) (`I3`)
  - Trainers & Evaluators: [train_gen_explicit.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/train_gen_explicit.py), [train_gen_implicit.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/train_gen_implicit.py), [train_eval_eseq.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/atpgllm/graph/scripts/train_eval_eseq.py), [eval_gen_explicit.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/scripts/eval/eval_gen_explicit.py), [eval_gen_implicit.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/scripts/eval/eval_gen_implicit.py), [export_i3_sketches.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/scripts/eval/export_i3_sketches.py), [verify_sim_parity.py](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/scripts/eval/verify_sim_parity.py)
- **Best Checkpoints:**
  - Track 1 Best Overall (`@16` + Size Scaling): [E3_cont_local/best.pt](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_explicit/E3_cont_local/best.pt) & [E3_cont/best.pt](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_explicit/E3_cont/best.pt)
  - Track 1 Best Pass@1: [E3_disc/best.pt](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_explicit/E3_disc/best.pt)
  - Stage 2 Multi-Cycle: [gen_eseq/best.pt](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_eseq/best.pt)
  - Track 2 Hybrid + GDPO RL: [I1/best.pt](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_implicit/I1/best.pt)
  - Track 2 Neural Memory + GDPO RL (zero fault list): [I2/best.pt](file:///proj/trela/christos/transformers_atpg/libatpgllm_gen-graph/runs/gen_implicit/I2/best.pt)
