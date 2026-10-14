**Replacing or augmenting the simulator reward with a learned reward model**

Prepared 14 October 2026 on branch `research-roadmap` (from `develop` `719ac91`). This is a design note, not a report of experiments.

**1. What the reward is today**

GRPO scores each trajectory with five objectives, normalised separately and combined with GDPO weights (`atpgllm/llm/reward_funcs.py`).

| Objective | Weight | Source |
|---|---|---|
| detection | 1.00 | TetraMAX fault simulation of the vectors in the trajectory's tool calls |
| activation | 0.25 | simulator state at the fault site |
| fidelity | 0.20 | agreement of the model's claimed outputs with the simulated outputs |
| format | 0.05 | parser checks |
| uniqueness | 0.10 | repeated vectors within a trajectory |

Detection, activation and fidelity are exact. They come from a simulator that is the ground truth for single stuck-at faults on combinational netlists. Rewards like these are what make RL on this task trustworthy, so any learned model has to argue for itself against a perfect verifier. A reward model is worth adding only where the simulator is slow, sparse, silent or unavailable.

* **Slow.** `TMAX_MAX_CONCURRENT=16` licence seats cap simulation throughput however many GPUs train. With `TRAIN_BEST_OF_N=32`, every prompt simulates 32 candidates only to keep the 16 with the largest reward variance (`atpgllm/training/best_of_n.py`).
* **Sparse.** A 24,576 token completion gets one reward vector at the end. Nothing tells the policy which of its reasoning steps were right.
* **Silent.** Some things we care about have no simulator check. Examples are whether the stated activation and propagation path is the one the vector actually uses, and how much a vector is worth to a whole pattern set rather than to one target fault.
* **Unavailable.** In analog test, one defect simulation is a SPICE run per measurement per Monte Carlo sample. The digital loop of one cheap exact check per rollout does not carry over. This is the strongest long-term reason to build a reward model here (see `ANALOG_TEST_PLAN.md`).

**2. Options**

| Option | What it predicts | Replaces or augments | Training data we already have | Main risk |
|---|---|---|---|---|
| A. Surrogate outcome model | $p(\text{detect} \mid \text{netlist}, \text{fault}, \text{vector})$ and the activation bit | Augments by screening candidates. Replaces only with audits | v4 ATPG vectors (positives). Confirmed misses from `tool_trajectories.failed_attempt`. About 49K evaluated slots under `runs/eval_results_*/*.slots.jsonl`. Sampled GRPO completions with rewards in W&B tables. | Reward hacking on vectors the surrogate scores wrongly |
| B. Process reward model | correctness of each reasoning step (activation condition, propagation path, side input values) | Augments with dense credit | Steps can be labelled by the simulator: every claim of the form "net n is 1 under this vector" is checkable in the good and faulty machine | Step segmentation of free text, label noise from claims that cannot be parsed |
| C. Set-level value model | marginal fault coverage that a vector adds to a pattern set ($n$-detect, hard-fault bonus) | Augments with a new objective | Fault simulation of the full fault list per circuit, computed offline once per vector | Expensive labels, and the policy's prompt is still single-fault |
| D. Preference model or direct preference optimisation | which of two completions is better | Replaces RL for an offline stage | Pairs ranked by the simulator (detects vs misses, fewer care bits, hard fault) | No exploration beyond the data. DPO-style training is a cheaper offline alternative, not a reward for GRPO |
| E. LLM judge (generative verifier) | explanation faithfulness, format edge cases | Augments the two log-only or low-weight checks | None needed beyond a rubric | Judge bias and cost. It must never score detection |

A process model (B) and a set-level model (C) add signal the simulator cannot give. A surrogate (A) only saves simulator time. A preference stage (D) is an alternative to the reward, not a reward. A judge (E) is the weakest option for this task.

**3. Recommended path**

The recommendation is A as a screen, then B, and C once the target moves from single faults to pattern sets. The simulator stays the source of truth throughout.

*Step 0. Measure before building.* Log, per GRPO step, the wall time spent waiting on TetraMAX versus generation and the optimiser. If simulation is under about 20% of step time, the surrogate's throughput argument fails and the work should go to B and C.

*Step 1. Surrogate detection model (option A).*

* Backbone choices, in order of cost. The first is the pretrained graph encoder from the graph-modality Stage A/B checkpoints, with the fault site and the vector as node features and a small classification head. The second is a LoRA classifier head on the policy LLM, reading the same prompt text as the policy.
* Labels: detection and activation from TetraMAX (or `fault_sim` for the cheaper path), with the v4 `circuit_split` manifest so circuits are disjoint across train, validation and test.
* Data mix: positives from v4, simulator-confirmed near misses (one to three flipped care bits, the same construction as the Stage C retry examples), random vectors, and the policy's own samples from the latest checkpoint. The last group matters most, because the surrogate is used on the policy's distribution, not on ATPG's.

*Step 2. Use it as a screen inside best-of-N.* Score all $N=32$ candidates with the surrogate, simulate the $k$ with the highest predicted uncertainty plus a fixed random audit fraction, and run the variance-based selection on simulated rewards only. The policy is never updated on a surrogate reward in this mode, so reward hacking is impossible by construction. The only cost is a worse choice of which candidates to keep.

*Step 3. Optional replacement with audits.* Use surrogate rewards for the confident candidates and the simulator for the rest, with at least 20% of trajectories simulated at random. Track surrogate-simulator disagreement on the audited set at every step. A rise in disagreement on high-reward samples is the signature of reward hacking. Retrain the surrogate on the newest audited samples at a fixed interval.

*Step 4. Process reward (option B).* Segment completions at the tool call boundaries and at sentences that assert a net value. Label each assertion by simulating the vector the trajectory finally used. Score a trajectory by its first wrong step or by the mean step correctness, as an extra GDPO objective with a low weight. This targets the known failure mode where the answer detects the fault for reasons that differ from the stated ones.

**4. Decision criteria**

Each step continues only if its gate passes. All numbers are on circuit-disjoint test splits and are reported separately for the fault difficulty buckets already used in the paper.

| Gate | Metric | Pass |
|---|---|---|
| Surrogate is usable as a screen | AUROC for detection on policy samples | ≥ 0.95, and ≥ 0.90 on the hardest bucket |
| Surrogate may replace the simulator for a candidate | precision of "detects" at the chosen threshold, and calibration error | precision ≥ 0.98 at a threshold that still covers ≥ 50% of candidates, ECE ≤ 0.02 |
| Screening helps | GRPO with screen vs simulator-only, equal wall time | higher detection rate on the fixed evaluation manifest (TetraMAX-scored) |
| Replacement is safe | audited disagreement on the top reward decile across training | does not increase over the run |
| Process reward helps | detection and fidelity with vs without B | fidelity rises without a drop in detection |

Final results in any paper are scored only by TetraMAX on held-out circuits, never by a learned model.

**5. What this buys for analog**

Steps 1 to 3 are the same machinery an analog version needs from day one, because there the simulator cannot be called for every rollout. A surrogate trained to predict "defect detected by this measurement" for transistor-level defects, audited by SPICE and continuously retrained on the policy's own samples, is the analog reward. Building and validating it first on digital faults, where perfect labels are cheap, tells us how much auditing it needs before the labels become expensive.
