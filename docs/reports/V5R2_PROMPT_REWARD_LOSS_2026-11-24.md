# v5r2: protocol prompt, claim and reading rewards, GDPO loss settings (2026-11-24)

The v5r schedule (jobs 530378 to 530384) was cancelled at warm-up step 5 and relaunched as v5r2 with
the changes below. Every switch is opt-in, so earlier runs on this branch keep their behaviour.

## 1. Prompt v2 (`ATPG_PROMPT=v2`, `atpgllm/training/prompt_protocol.py`)

**Why.** The dataset system message was one sentence ("You are an ATPG assistant used to generate
test patterns for structural Verilog netlists.") and the user message only asked for a test vector.
Nothing stated what detection is, what x means, how to read the simulator's answer, that a miss
calls for another call, the call budget, or that the answer is checked by simulation. Base Granite
reads the Good/Bad table at balanced accuracy 0.866 when the question says what to look for (reading
test 530363), so the rules belong in the prompt.

**What.** `ConversationExample._prepare_record` replaces the system message of every prompt (SFT
rows, RFT sampling, GDPO, evaluation and manifests all go through it) with `SYSTEM_PROMPT_V2`:

* detection: at least one primary output is 0 in one machine and 1 in the other, and an x does not count;
* three-valued vectors: 1, 0 and x (don't care), x written by leaving the net out, so every bit matters;
* the procedure: plan, call, read the outputs as Good/Bad pairs first, call again after a miss
  (at most 8 calls), answer with the three fields, which are simulated again from the bits they state;
* `NOT_DETECTED: "<fault>"` as the honest stop, and never a claim the simulator did not show.

With the tool schema it takes 1,204 prompt tokens against 405 before.

## 2. Tool schema and the x rule (`atpgllm/training/tools.py`)

**Root cause of the unexplained `output_vector`.** The schema is generated automatically
(`transformers.get_json_schema`) from a placeholder function: its name, its type hints and the `Args:`
lines of its docstring, nothing else. That docstring said only "dictionary of output nets and their
values" and had no `Returns:` section. The rules live elsewhere, in `data_preprocessing/tetramax_backend.make_request`:
both vectors must name exactly every input and every output, x is accepted, and `output_vector` is
validated but never simulated. The automation worked. Its source text was the problem.

**What.** A second placeholder with a full docstring is used under v2 (same name and arguments): what
each argument holds, that a left-out net is x, that `output_vector` is a prediction that does not
decide detection, and what the tool returns. Under v2 the tool handler fills every input and output a
call leaves out with x before TetraMAX (`fill_dont_cares`), the reward does the same when it simulates
a call again, and SFT tool calls state their care bits only (`care_only`), as final answers already did.

## 3. Reward profile `staged_v2` (`TMAX_REWARD_PROFILE=staged_v2`, contract `atpg-rewards-staged-v2`)

**Why.** Under `staged`, after a miss a false DETECTED answer scored above an honest stop (format
gave full credit for writing the three fields), and nothing rewarded reading the tool answer.

**What.** The seven staged objectives plus two:

| objective | value | weight |
|---|---|---|
| `claim` | true detection claim +1, false claim -1, honest NOT_DETECTED stop (no executed call detected) +0.25, NOT_DETECTED although a call detected -0.5, no final statement 0 | 0.5 |
| `reading` | mean over tool answers: +1 read right (verdict and every Good/Bad pair listed), -1 read wrong, 0 no verdict | 0.3 |

An honest stop is a complete final turn for `format`. The verdict parser is shared with the GDPO gate
(`tool_feedback.reading_verdict`, `gate_report.reading_claims`).

## 4. GDPO loss (`training_code.grpo_algorithm_settings`, environment)

| setting | before | v5r2 | note |
|---|---|---|---|
| `IMPORTANCE_SAMPLING_LEVEL` | sequence (hard-coded) | token | with one ratio per token the entropy mask picks the tokens that learn |
| `TOP_ENTROPY_QUANTILE` | 0.8 | 0.2 | the top 20% of tokens by entropy (the forking tokens) |
| `NUM_ITERATIONS` | 1 | 1 (clip A/B, 2026-11-26) | 1 means ratio 1 at the only update, so clipping never acts |
| `EPSILON`, `EPSILON_HIGH` | 0.2, 0.2 | 0.2, 0.2 (clip A/B) | the range only acts when `NUM_ITERATIONS` is above 1 |
| `loss_type` | dapo | dapo | kept |
| GDPO advantage scaling | per objective per group, then batch | same | kept (`scale_rewards=False`) |

Clipping was measured inactive: clip ratio 0.0 on all 20 logged steps of GDPO v4 job 521449
(one optimizer step per generation batch). The clip A/B (`runs/clip_ab` on juno) trains from the v5
warm-up checkpoint-100 with the v1 prompt and the settings above, 16 prompts x 8 completions per
generation batch, same prompts in both arms: `mu1` one step per batch (12 steps), `mu2` two steps
per batch with the clip range [0.8, 1.28] (24 steps). It compares clip ratios, rewards on the same
generation batches and the 250-fault fixed evaluation at the start and the end
(`compare_clip_ab.py` in the juno `atpg_v5r` folder).

**Result (2026-11-26).** Both arms start at 17.2% answer detection, with the same outcome on every
fault. After the same 12 generation batches, mu2 detects 18.0% and mu1 16.8% (paired change +1.2
points, 95% interval -4.4 to +6.8). A tool call detects on 28.0% against 22.8% (+5.2, -0.4 to +11.2),
and false claims are 9.2% against 11.6%. The second update does make clipping act, but at learning
rate 5e-6 one LoRA update moves the policy so little that the range clips 0.07% of tokens on average
(at most 0.15%). The test therefore measured more policy movement per batch rather than clipping. It
costs 51 against 36 minutes per batch, and entropy falls faster (0.080 against 0.101 at batch 12).
**Decision:** `NUM_ITERATIONS=1`, `EPSILON_HIGH=0.2`, the committed defaults.

In both arms about 72% of episodes end without a verdict and none ends with `NOT_DETECTED`. These arms
ran the v1 prompt, which has no `NOT_DETECTED` rule, so the same numbers under prompt v2 come from
the RFT phase 1 start evaluation. That evaluation scores with the default profile, so its slots are
rescored offline for the claim categories. A cost for ending without a verdict and examples that end
with `NOT_DETECTED` wait for that result.

## 5. Window 65,536

Warm-up and round SFT: `MAX_MODEL_LEN` 65,536, prompts up to 32,768. RFT sampling and evaluation:
prompts 32,768, completions 32,768. GDPO: prompt 32,768, completion 32,768. The retry rows were rebuilt
under v2 with the 65,536 limit (job 531056), and the benchmark and GDPO fixed-evaluation manifest were
rebuilt with v2 prompts and the new window (531060), because manifests store rendered prompts and pin
the window in their protocol. Memory smoke 531042: two SFT steps on rows of 65,200 tokens on one H200.

## Tests

`tests/unit/test_protocol_v2.py` (prompt, schema, fill and care-only rules, SFT rendering, reading
parser, claim and reading scores, re-simulation with x, loss settings). Full unit suite 506 passed.
