# Test program generation: plan and design

Branch `test-program` in both repos, cut from `develop` on 2026-11-03 (libatpgllm 309505e, data_preprocessing ffafa20). Worktrees are `libatpgllm_test-program` and `data_preprocessing_test-program`. This is revision 2 of the design (2026-11-04). It folds in the answers to decisions D1 to D9 and the TetraMAX probes those answers required. No implementation has started.

## 1. Goal

The v4 workflow conditions the model on a netlist, one stuck-at fault and its location, and asks for one vector that detects it. The tool simulates that single vector against that single fault. The model never sees coverage, never reasons about which faults remain, and never decides how many vectors a circuit needs.

The new task gives the model only the netlist. The model writes a complete test program as a JSON object with two sections. The stuck-at section is a list of single vectors. The transition section is a list of pairs, each with an initialization vector T0 and a launch vector T1. Every vector carries its inputs and its expected outputs, and both may contain don't cares. A fault simulation tool scores the whole program against every stuck-at and every transition fault of the circuit and returns coverage plus the faults that remain undetected. The model then rewrites the program to close those holes, and repeats. This is the coverage closure loop of LLM4Cov (`docs/papers/llm4cov.pdf`) moved from functional testbenches to structural netlists, with the fault list in place of functional coverage bins.

The test program is the language of test in its most literal form. Writing one asks for skills the v4 task cannot express. The model has to choose vectors for a whole fault list, set the initial value of a net in T0 before T1 switches it, decide which input bits matter and leave the rest as don't cares, and keep responses consistent with the good machine. No length limit is imposed. The reward first lets the program grow as long as coverage grows, and later asks for the same coverage in fewer test cycles (Section 6.4).

The training path is new from the base model. A dataset named `dataset-test-program-v1` is built from TetraMAX, an SFT warm start teaches the format and the reading of fault simulation reports, and alternating rounds of RFT and GDPO push coverage up with the simulator in the loop. A second arm distills a larger model into the same student, to test whether distillation beats training the small model directly (Section 6.5).

## 2. Facts measured before the design

Scripts and logs for these probes are in the session scratchpad. None of them changed a repository.

### 2.1 Circuit and program sizes

Over the 3,281 accepted v4 circuits (2,832 train, 182 validation, 267 test), read from the TetraMAX stuck-at STIL files in `data/freeset/v4_source/out/<module>/simulation.stil`:

| Quantity | min | q1 | median | q3 | p95 | max |
|---|---|---|---|---|---|---|
| ATPG patterns | 1 | 7 | 20 | 64 | 161 | 944 |
| primary inputs | 1 | 4 | 8 | 32 | 80 | 638 |
| primary outputs | 1 | 2 | 5 | 19 | 69 | 800 |
| uncollapsed stuck-at faults | 6 | 36 | 118 | 370 | 788 | 2,878 |
| stuck-at program bits, (PI + PO) × patterns | | | 273 | | 18,512 | 859,040 |

50 circuits have ATPG test coverage below 100%, and UD (undetectable) faults reach 2,077 in one circuit.

### 2.2 Transition faults in TetraMAX

TetraMAX O-2018.06-SP1 accepts `set_faults -model transition` with `set_delay -launch_cycle any` on these clockless combinational designs, both for fault simulation of external patterns and for transition ATPG. No license error appeared in single sessions.

**Explicit pairs are TetraMAX's native transition format.** Transition ATPG writes every test as one pattern made of a force-only statement and a capture, `"pattern k": V { "_pi"=T0; } Call "capture" { "_pi"=T1; "_po"=R1; }`. T0 is applied but not measured, and the response is compared only after T1. This matches the T0 and T1 of decision D2 directly. The probes of 2026-11-04 established four rules for reading such patterns back.

1. **Mode order.** The transition model and `set_delay -launch_cycle any` must be set before `set_patterns` and `run_simulation`. If the good machine simulation runs first, TetraMAX reports all 43 patterns of the probe circuit's own transition ATPG as failing with 528 failing measures, which is false. With the order fixed, the same file has 0 failing patterns and 626 of 626 testable transition faults detected (100%), with the X bits of ATPG left in place.
2. **Pairs are independent.** In the mux probe, pair 0 is (100, 000) and pair 1 is (100, 100), so the only rising edge on `i1` runs from the T1 of pair 0 to the T0 of pair 1. TetraMAX leaves `str i1` not detected. A launch is credited only inside a pair.
3. **Stuck-at needs a separate view.** Simulated for stuck-at faults, the same transition file reaches only 36.25%, because T0 is never measured. The stuck-at view therefore lists every vector as its own capture.
4. **One capture per pattern.** A pattern with two captures switches TetraMAX to its sequential PROOFS engine, and the basic simulation that follows sees no patterns at all. This form is not used.

**Don't cares.** An `N` (X) input off the sensitized path is harmless. The pair (0x0, 1x0) detects `str i1` with `i2` unknown. An X at the fault site blocks initialization, as measured on 2026-11-03. A fault whose effect reaches an output only as X is classified possibly detected (PT), not detected. An expected output written as `X` is not compared, so it detects nothing. An expected 0 or 1 where the good machine gives X is reported as a failing measure. `run_simulation -update` rewrites the expected outputs to the good machine values in both directions, turning a stated X into `L` where the output is known and a stated `H` into `X` where it is not.

### 2.3 Probe circuit `1028_ct_idu_rf_pipe2_decd`

The circuit has 32 inputs, 93 outputs, 142 stuck-at ATPG patterns, 756 uncollapsed faults per model, 65 stuck-at UD and 130 transition UD. Test coverage as TetraMAX reports it, with consecutive vectors as launch pairs:

| Program | Vectors | Stuck-at | Transition |
|---|---|---|---|
| stuck-at ATPG patterns with X left in (v4 STIL, `-fill X`) | 142 | 100.00% | 63.74% |
| same patterns, X filled with 0 | 142 | 100.00% | 84.35% |
| same patterns, X filled at random, ATPG order | 143 | 100.00% | 98.56% |
| same, reversed order | 143 | 100.00% | 98.08% |
| first 86 of the randomly filled stuck-at patterns | 86 | 100.00% | 97.76% |
| transition ATPG, 43 pairs flattened and filled at random | 86 | 100.00% | 100.00% |
| transition ATPG, 43 explicit pairs with X kept | 86 | not simulated | 100.00% |
| uniform random program, 3 seeds | 86 | 89.2 to 91.8% | 78.4 to 82.1% |
| uniform random program, 3 seeds | 43 | 83.9 to 86.4% | 67.4 to 71.7% |
| alternating all zeros and all ones | 86 | 47.47% | 32.11% |

(The 143 includes the all-zero precondition vector, which the extraction picked up as a pattern.)

Three things follow. First, the low transition coverage of the v4 STIL patterns is mostly an artifact of X. Under pessimistic simulation an X at the site blocks the launch, and once the X bits are filled the stuck-at set reaches 98.56%. Second, transition ATPG with its X bits kept still reaches 100% as explicit pairs, because ATPG placed care bits where the launch needs them. A program can therefore keep don't cares and lose nothing, as long as the right bits are specified. Third, the headroom that matters is against random programs of equal length. At 86 vectors the reference reaches 100% on both models while random programs reach about 90% stuck-at and 80% transition. TetraMAX credits PT at one half, which is how the 63.74% arises from 363 DT and 72 PT over 626 testable faults.

### 2.4 Token cost of the JSON format

Measured with the Granite 4.2 8B tokenizer. The 43 transition ATPG pairs of the probe circuit, written in the JSON format of Section 3.3 with X kept, cost 5,435 tokens (12,492 characters, 2.30 characters per token, 0.51 tokens per program bit). The T0 outputs in this count were copied from T1 as stand-ins, so the true count differs slightly. The same program with every X filled at random costs 5,720 tokens, so don't cares also save tokens. Outputs dominate, at 93 of the 125 bits of each vector. The mux program of Section 3.3 costs 249 tokens.

At 0.51 tokens per bit the v4 stuck-at programs alone would cost about 140 tokens at the median and about 9,400 at p95. A pair program carries two vectors per test, so the real figures come from the reference programs of Phase 1. Programs of the largest circuits will not fit any practical generation limit.

### 2.5 Cost and reusable code

One session simulating a whole program for both models takes 0.25 s of wall time on the probe circuit. A loop that simulates one pattern at a time and writes every fault class after each pattern, which the report of Section 3.4 needs, takes 0.55 s for 142 patterns. The seat pool is configured for 16 concurrent sessions (`max_concurrent_seats`), shared with every other run on this host.

`tetramax_batch.detected_stem_faults` already maps TetraMAX pin faults to declared net stems and runs per-pattern fault simulation in one session. `pattern_mapping` (`stil-signal-groups-v2`) fixes the PI and PO order of each STIL file.

## 3. Task definition

### 3.1 Faults and coverage

**The fault list never enters the conversation** (decision D5). The prompt holds the netlist and the declared order of inputs and outputs, nothing else. The fault list lives inside the simulator, which builds it from the netlist with `add_faults -all`. The uncollapsed list holds two faults per pin and fault model, so it grows linearly with the netlist. In v4 it has a median of 118 stuck-at faults and a maximum of 2,878, and the transition list has the same size. A 1,000 gate netlist with about four pins per gate carries about 8,000 faults per model, which is why the report shows exact counts and a short list, never the whole list (Section 3.4).

Two choices remain about the list the simulator scores against. The uncollapsed list keeps our coverage equal to the number TetraMAX reports and an industrial flow quotes. The collapsed list merges equivalent faults, so an inverter's input and output faults count once and the list is shorter. The undetected list in the report shows one representative per equivalence class in either case, with the size of its class, as TetraMAX already groups them.

**Credit rules.** A stuck-at fault is `sa0` or `sa1` on a pin. A transition fault is `str` (slow to rise) or `stf` (slow to fall) on the same pins. Stuck-at faults are credited over every vector the program applies, meaning each vector of the stuck-at section and each T0 and T1 of the transition section, each simulated as a static capture. A tester applies all of them, and an industrial flow runs transition ATPG first and tops off stuck-at second for this reason. Transition faults are credited only inside a pair. A slow-to-rise fault on net $n$ is detected by pair $k$ when the good machine holds $n$ at 0 under $`T0_k`$ and $`T1_k`$ detects $n$ stuck-at-0. Slow to fall is the mirror case. This is the zero-delay transition model TetraMAX applies with `-launch_cycle any`, so glitches and path delays are outside its scope.

Coverage is test coverage with undetectable faults removed from the denominator, and only DT counts. A PT fault earns nothing, because an X reached the observation point and a tester cannot rely on it. TetraMAX's own number, with PT at one half, is logged next to ours.

```math
C(P) = \frac{|\{f \in T : f \text{ is DT under } P\}|}{|T|}
```

Here $P$ is the program and $T$ is the set of testable faults, meaning all faults that TetraMAX does not classify as UD. Stuck-at and transition coverage are computed separately as $`C_{\mathrm{sa}}`$ and $`C_{\mathrm{tf}}`$.

### 3.2 Program length

The prompt states no budget (decision D4). The model decides how many vectors and pairs a circuit needs. The length of a program $P$ is measured in test cycles,

```math
L(P) = n_{\mathrm{sa}}(P) + 2\, n_{\mathrm{tf}}(P)
```

where $`n_{\mathrm{sa}}`$ is the number of stuck-at vectors and $`n_{\mathrm{tf}}`$ the number of pairs, since a tester spends one cycle on each vector of a pair.

Generation still has a token limit, but it is a practical limit of the trainer, not part of the task. It is set per circuit from the token count of the reference program, with generous headroom, and a program cut off by it fails the format check. Padding is answered by the reward (Section 6.4), not by a cap.

### 3.3 Program format

The program is a JSON object with the two keys the request named. Entries are indexed by consecutive string keys from `"0"`. A vector is a two-element array of strings, the inputs and then the expected outputs, in the input and output order declared in the prompt. That order is the order of the STIL `_pi` and `_po` signal groups. A pair is an object with the keys `T0` and `T1`. Strings use `0`, `1` and `x`.

The mux below has inputs `i1 i2 s`, output `o`, and computes $o = i_1$ when $s = 0$ and $o = i_2$ when $s = 1$.

```json
{"stuck-at": {"0": ["100", "1"], "1": ["x01", "0"]},
 "transition": {"0": {"T0": ["0x0", "0"], "T1": ["1x0", "1"]},
                "1": {"T0": ["1x0", "1"], "T1": ["0x0", "0"]},
                "2": {"T0": ["x01", "0"], "T1": ["x11", "1"]},
                "3": {"T0": ["x11", "1"], "T1": ["x01", "0"]},
                "4": {"T0": ["010", "0"], "T1": ["011", "1"]},
                "5": {"T0": ["011", "1"], "T1": ["010", "0"]},
                "6": {"T0": ["100", "1"], "T1": ["101", "0"]},
                "7": {"T0": ["101", "0"], "T1": ["100", "1"]}}}
```

Pairs 0 and 1 raise and lower `i1` while `s` is 0, and leave `i2` as a don't care because the mux does not look at it. Pairs 2 and 3 do the same for `i2` with `s` at 1. Pairs 4 to 7 switch `s`. In pairs 4 and 5 the data inputs are 0 and 1, so the change travels through the AND gate that `s` drives directly. In pairs 6 and 7 they are 1 and 0, so it travels through the inverter and the other AND gate. TetraMAX scores this program at 100% on both models, and the two stuck-at vectors add nothing (Section 3.4).

The semantics of `x` follow the probes of Section 2.2. An input `x` is a don't care and is simulated as unknown, never filled, so coverage credits only what the specified bits guarantee. An output `x` means the output is not compared, and it is allowed only where the good machine itself is X. Writing `x` over a known output counts as a response error, which closes the loophole of masking every output to get perfect fidelity. The T0 response is the circuit's output under T0 alone. It is checked for fidelity and earns stuck-at credit, even though TetraMAX does not measure it inside a pair.

### 3.4 Tool contract

One new tool replaces the single-vector tool for this task.

```
fault_simulate_program(program: object, doc_id: str) -> str
```

The tool validates the JSON (keys, consecutive indices, string widths, alphabet), simulates the program in TetraMAX for both fault models (Section 4), compares every stated output with the good machine, and returns a report. The two examples below come from TetraMAX runs on the mux. Their layout is written by hand, since the renderer does not exist yet.

The program of Section 3.3:

```
SIMULATION REPORT for mux
program: 2 stuck-at vectors, 8 transition pairs, 18 test cycles
expected outputs: 18 of 18 vectors correct
stuck-at: 22 of 22 testable detected (100.0%), 0 possibly detected, 0 undetectable
transition: 22 of 22 testable detected (100.0%), 0 possibly detected, 0 undetectable
first transition detections by pair: 0:4 1:4 2:2 3:2 4:2 5:2 6:3 7:3
first stuck-at detections by pair (T0/T1): 0:4/7 1:0/0 2:2/3 3:0/0 4:2/1 5:0/0 6:0/3 7:0/0
first stuck-at detections by stuck-at vector: 0:0 1:0
redundant entries: stuck-at 0, stuck-at 1
```

An earlier version of the same program, with `["0x1", "0"]` as stuck-at vector 1 and without pairs 6 and 7:

```
SIMULATION REPORT for mux
program: 2 stuck-at vectors, 6 transition pairs, 14 test cycles
expected outputs: 13 of 14 vectors correct
  stuck-at 1, output o: stated 0, good machine x
stuck-at: 19 of 22 testable detected (86.4%), 3 possibly detected, 0 undetectable
transition: 16 of 22 testable detected (72.7%), 0 possibly detected, 0 undetectable
first transition detections by pair: 0:4 1:4 2:2 3:2 4:2 5:2
first stuck-at detections by pair (T0/T1): 0:4/7 1:0/0 2:2/3 3:0/0 4:2/1 5:0/0
first stuck-at detections by stuck-at vector: 0:0 1:0
redundant entries: stuck-at 0, stuck-at 1
undetected transition faults (2 classes, 6 faults):
  stf n2 (3 equivalent)  not propagated: no T1 sets the final value and carries it to an output
  str n2 (3 equivalent)  not launched: T1 of pair 0 would detect it, but T0 does not hold the site at 0
possibly detected stuck-at faults (1 class, 3 faults):
  sa1 n2 (3 equivalent)  reaches an output only as x
```

The second report shows what the model has to reason about. `n2` is the inverter output, and it reaches `o` only through the AND gate whose other input is `i1`. Pair 0 (0x0, 1x0) observes `n2` at 1 in T1, so it would detect a slow rise, but its T0 also holds `n2` at 1, so nothing rises. No T1 observes `n2` at 0, which needs `s` at 1 with `i1` at 1 and `i2` at 0, so a slow fall is never propagated. The repair is the pair (100, 101) and its mirror, and the response error comes from `i2` being unknown while `s` selects it. TetraMAX reports this program at 93.18% stuck-at because it credits the three PT faults at one half. Our metric gives 86.4%.

The report rules are:
- Counts are always exact. Lists are capped at 32 classes per fault model and ordered by gate in netlist order, because UD and ND lists reach thousands on large circuits.
- A stem fault is named by its net as in v4 (`sa1 n2`). A fanout branch fault is named by its pin (`sa0 U4/B2`), as TetraMAX names it.
- Each undetected transition class carries one diagnosis from the stuck-at detections of every T1 in the static view. *Not propagated* means no T1 detects the matching stuck-at fault (`sa0` for a slow rise, `sa1` for a slow fall), so no T1 sets the final value and carries it to an output. *Not launched* means some T1 would detect it, and the report names those pairs, but their T0 does not hold the site at the initial value (or leaves it at x). TetraMAX's own NC and NO subclasses are not used for transition faults, because the probes showed that they do not reflect whether T0 launched anything. For stuck-at faults NC and NO give *not excited* and *excited but not propagated*.
- Response errors are listed by section, index and output, capped at 16.
- Entries with no first detection are listed as redundant. Detection by a vector or a pair does not depend on the other entries, so removing every redundant entry leaves both coverages exactly unchanged.

### 3.5 State and episode

Decision D8 asked what "no history" means. It is LLM4Cov's single-step state. In round $t$ the prompt holds the system prompt, the netlist with its input and output order, the latest program, and the report the simulator produced for it. It does not hold the programs, reports or reasoning of rounds before $t$. The model answers with reasoning and one tool call carrying a complete new program. The simulator turns that program into the next state, and the conversation of round $t+1$ starts fresh from it. The program itself is the memory, since everything the model learned in earlier rounds is either in that program or in its report. Round 0 has an empty program and no report.

There are two reasons. First, length. A p95 program costs several thousand tokens and a large netlist prompt reaches 8,000, so carrying three rounds of programs and reports would exceed the context budget on the larger circuits, while one state stays about the size of one netlist plus two programs. Second, LLM4Cov measured that the memoryless agent matches or beats the agent with full history (their Table 1) on both a 4B and a 30B model.

What the state forgets is which ideas failed in earlier rounds. A one-line coverage history (round, $`C_{\mathrm{sa}}`$, $`C_{\mathrm{tf}}`$, test cycles) costs a few tokens and keeps the trend visible, and is the recommended addition. A variant puts the best program so far in the state instead of the latest, which agrees with D7 but hides from the model what its own last program did.

An episode runs for $N$ rounds (default 3, as in LLM4Cov). While the length objective is off it also stops once both coverages reach 100%. The deliverable is the best program of the episode (decision D7), ranked by $`C_{\mathrm{sa}} + C_{\mathrm{tf}}`$ and then by fewer test cycles. The final program is reported as well.

## 4. Simulator (data_preprocessing)

A new module `program_sim.py` and Tcl script `scripts/tmax_program_fault_sim.tcl` simulate one program with two pattern views written from the same JSON.

1. **Static view.** Every vector as its own `Call "capture"`, with the pairs first (T0 then T1 of each pair, in index order) and the stuck-at section after them. `run_simulation -update` gives the good machine response of every vector including X, and fidelity compares the stated outputs with those responses bit by bit. Stuck-at fault simulation runs one pattern at a time with the fault list kept, so the drop in active faults gives the first detections of each vector.
2. **Pair view.** The transition model and `set_delay -launch_cycle any` are set first, then each pair is written as `V { "_pi"=T0; } Call "capture" { "_pi"=T1; "_po"=R1; }`, then transition fault simulation runs one pair at a time for first detections.
3. **Outputs.** The class of every fault in both models, first detections for every vector and pair, response errors, and the good machine value of each fault site under each T0 and T1, which the diagnoses of Section 3.4 need.

Coverage is computed from the model's inputs with the good machine responses as expected values, so a response error lowers `fidelity` but does not also change coverage. The two objectives stay separate, and the RFT keep rule requires both.

The same module offers top-off ATPG and compaction. Top-off fault simulates an existing program, runs ATPG only on the faults that remain, and appends the new tests. Transition top-off writes native pairs, which map one to one onto JSON pairs. Stuck-at top-off follows it. Both use `-fill X`. Top-off is the expert transition for training data (Section 5) and RFT imitation (Section 6.3). Whether top-off from external patterns works in transition mode has not been run yet and is a Phase 0 check. Compaction removes redundant entries exactly, and can also run reverse-order fault simulation and TetraMAX's own pattern compaction to find a shorter program at equal coverage.

TetraMAX stays the single authority, as in v4. The reward needs only the final class of each fault, which took about 0.25 s per program on the probe circuit with one pattern set simulated for both models. The full report with first detections is needed only for states that enter the buffer, for RFT data and for evaluation. Whether two views fit in one session, whether the 16 seats are really free while other runs share the pool, and whether transition simulation draws a separate license feature are measured in Phase 0. The existing Python `fast_fault_sim` remains an independent check during development.

## 5. Dataset `dataset-test-program-v1`

### 5.1 Reference programs

For each v4 circuit, TetraMAX builds a reference program in four steps.
1. Transition ATPG with `-fill X`, so care bits stay specified and don't cares stay `x`. Its pairs become the transition section.
2. Stuck-at fault simulation of every pair vector in the static view, then stuck-at top-off with `-fill X` on the faults that remain. Its vectors become the stuck-at section.
3. Expected outputs of every vector from the good machine (`run_simulation -update`), with `x` where the good machine is X.
4. A final simulation of both views for fault classes, first detections and site values.

On the probe circuit step 1 alone reaches 100% transition coverage in 43 pairs with X kept. How much stuck-at top-off step 2 adds on top of pairs with don't cares has not been measured.

A compact reference is built next to it by removing redundant entries and then running TetraMAX compaction, which gives the shortest known program at full coverage. It anchors the length objective (Section 6.4) and the evaluation.

**Random baselines on a length grid.** Without a budget, the random baseline has to follow the length of the program it is compared with. For each circuit, 32 programs of uniformly random fully specified pairs are simulated at each length of a doubling grid in test cycles (2, 4, 8 and so on) up to four times the reference length. For each fault $f$ and length $L$ the fraction of programs that miss $f$ is stored as $`m_f(L)`$, separately for stuck-at and transition faults, and values between grid points are interpolated in $\log L$. These numbers give the random baseline at any length (Section 7) and the difficulty weights of the reward (Section 6.4).

### 5.2 Scope and split

The circuits and the circuit-disjoint split are taken unchanged from the v4 manifest, so no model trained on v4 has seen a validation or test circuit of this dataset. A row holds the netlist, the state program, its report, the reasoning and the target program, so its size is set by two programs and a netlist. Rows that exceed the SFT sequence limit are dropped and logged, as v4 drops long rows. The fraction of circuits that survive is computed in Phase 1 from real token counts of the reference programs, since the bit counts of Section 2.1 cover stuck-at programs only.

### 5.3 Row kinds

Every row is one transition $`(s_t, x_{t+1})`$ from a state to a target program. The state's report is always produced by the real simulator, never written by hand. Each state comes from the reference program and a seeded generator.

| Kind | State | Target | Teaches |
|---|---|---|---|
| direct | empty program | reference program | writing a full program from the netlist |
| truncated | reference with 25% to 75% of its entries removed | kept entries plus top-off | keeping working tests and closing holes |
| random start | random fully specified program | entries with first detections kept, plus top-off | reading a report about a weak program |
| broken init | reference with the T0 of some pairs replaced so it no longer sets the initial value | corrected T0 | initialization |
| stuck-at only | the v4 stuck-at ATPG program as a stuck-at section, no pairs | transition top-off added | how stuck-at and transition tests relate |
| bad responses | reference with 5% of output bits flipped or set to `x` over known values | corrected responses | good machine simulation |
| padded | reference plus duplicate and random entries with no first detection | redundant entries removed | keeping a program free of padding |
| compaction | full coverage program longer than the compact reference | compact reference | compaction, used only after the length objective is on |

The truncated and random start kinds dominate, following LLM4Cov's finding that low coverage states carry the most corrective signal. Each circuit contributes several rows of each kind with different seeds. The training set is therefore well above the 2,832 train circuits, and its size is set in Phase 1 against the SFT budget. Compaction rows are held out of the first SFT stage and enter only in the stage-conditioned SFT that follows the switch of Section 6.4.

### 5.4 Reasoning content

The reasoning in each target comes from facts the simulator already produced, rendered by templates the way v4 renders its reasoning:
- which report lines the new program responds to
- which state entries are kept and how many first detections each makes
- for each added pair, the net it switches, why T0 sets the initial value, and the gates through which T1 carries the effect to an output (`fault_propagation_gates`, `backtrack_nets`)
- which inputs are left as `x` because they lie outside the cones of the faults that entry targets
- for each added stuck-at vector, the faults it detects first

Every statement can be checked against the simulator. The teacher of Section 6.5, Granite 4.2 30B, rewrites these templates into natural reasoning, and `check_reasoning_trace` must still verify every fact. The STaR pipeline (`scripts/star`) remains the fallback.

### 5.5 Row schema

The parquet rows keep the v4 conversation columns (`system_content`, `user_content`, `reasoning_content`, `answer_content`, `module_name`, `netlist`, `netlist_id`, `circuit_id`, `mapping_version`). They add `row_kind`, `round`, `program_before`, `report_before`, `program_after`, the four coverages before and after, test cycles, pair and vector counts, redundant entries, the fraction of `x` bits, and a fault table for each circuit (fault, model, class, equivalence class size, $`m_f`$ on the grid, v4 difficulty band where one exists). The manifest gains a simulator version and fingerprint, so `simulator_provenance` can refuse a resume across simulator changes as it does now.

## 6. Training

### 6.1 Starting point

Training starts from the base model, not from a v4 checkpoint (decision D6). The working assumption is Granite 4.2 8B, the base of v4, so that results compare with v4 at equal size. This still needs confirmation.

### 6.2 SFT warm start

SFT trains on all row kinds except compaction. A row is one state prompt and one assistant turn holding the reasoning and the tool call with the JSON program. Success means a model that writes valid JSON, gets every response right, and beats random programs of its own length on the validation circuits, reported by band.

### 6.3 RFT rounds

Each round follows LLM4Cov's coverage-guided rejection fine-tuning.
1. The current policy runs two rounds from the empty state on training circuits.
2. Up to three intermediate states per circuit are selected: the worst coverage state, a failed state if one exists, and the median state when it differs enough from the worst.
3. Transitions from the selected states come from two sources. The *imitation* source is TetraMAX top-off from that state, which gives an exact expert transition on a state the student actually reached. The *self* source is the policy's own samples.
4. A transition is kept when its JSON is valid, every response is correct, it carries a real tool call (the 10% of v4 RFT rows without one must not recur), and it raises the weighted coverage of Section 6.4 by at least $\tau$. The state and the target are scored with the same weights, which are fixed for each circuit, and easy faults carry little weight, so padding with easy vectors gains little.
5. Redundant entries are removed from every kept target before it enters SFT, which is exact by Section 3.4. SFT targets therefore never contain padding, while every useful entry stays. Among kept self samples the largest gain wins, and fewer test cycles break a tie. After the switch of Section 6.4, a transition that keeps both coverages and cuts test cycles by a set fraction is also kept.
6. SFT continues from the previous round's checkpoint on that round's data only. LLM4Cov found staged training beats training on the union of all rounds.

Early rounds lean on imitation and later rounds on self samples, as the student approaches the expert. The expert here is exact, so imitation never teaches a wrong transition.

### 6.4 GDPO and the length schedule

A GDPO group is $K$ samples from the same state. The objectives are:

| Objective | Value |
|---|---|
| `sa` | weighted stuck-at coverage $`C^{w}_{\mathrm{sa}}`$ of the new program |
| `tf` | weighted transition coverage $`C^{w}_{\mathrm{tf}}`$ of the new program |
| `fidelity` | fraction of stated output bits that match the good machine, with `x` correct only where the good machine is X |
| `format` | valid JSON with the right keys, indices, widths and alphabet |
| `lean` | minus the redundant test cycles divided by $`L_{\mathrm{ref}}`$, the length of the reference program |
| `excess` (optional) | weighted coverage minus the mean weighted coverage of random programs as long as $P$ |
| `compact` | length objective, off in the first stage |

The weighted coverage gives a fault more weight the more often random programs as long as the reference miss it:

```math
C^{w}(P) = \frac{\sum_{f \in T} w_f \, d_f(P)}{\sum_{f \in T} w_f}, \qquad w_f = \epsilon + (1 - \epsilon)\, m_f(L_{\mathrm{ref}})
```

In this formula $`d_f(P)`$ is 1 when program $P$ detects testable fault $f$ (DT) and 0 otherwise, $`m_f(L_{\mathrm{ref}})`$ is the fraction of random programs as long as the reference that miss $f$, and the floor $\epsilon = 0.1$ keeps easy faults from being ignored. The weights are computed once for each circuit and shared by every sample of a group, so a program that detects more faults never scores lower. Weights that followed each program's own length would break this. With 90 easy and 10 hard faults, a 10 cycle program that detects every easy fault and 5 hard ones would score 0.922, while a 40 cycle program that detects every easy fault and 7 hard ones would score 0.877, because its length lowers the weight of the easy faults both programs detect. Padding is answered instead by three things. Easy faults carry little weight, `lean` charges every redundant cycle, and the optional `excess` objective charges exactly what random vectors of the same length would have bought. For a fixed length it rises with every new detection, and it is computed with the same weights. Unweighted coverage is logged alongside.

The length schedule follows the request in two stages.
- **Grow.** `compact` has weight 0. Coverage drives the program to grow for as long as new entries detect new faults, and `lean` stops it from growing with entries that detect nothing. There is no bonus for the number of entries. Even a bonus restricted to entries that are not redundant would pay the model to spread its detections thin, one new fault per vector, which teaches the opposite of compaction. If an explicit push toward longer programs is still wanted, the safest form is a bonus for useful entries capped at the length of the reference and dropped at the switch (decision D13).
- **Compact.** `compact` is switched on and its weight is raised over a set number of steps. A sample whose two coverages are within $\delta$ of the best sample in its group scores $`-\log\big(L(P) / L_{\mathrm{c}}\big)`$, where $`L_{\mathrm{c}}`$ is the length of the compact reference. Every other sample scores the group minimum, so a shorter program earns nothing unless it keeps the coverage. The switch is triggered when validation coverage stops improving under the patience rule of the driver.

Because GDPO normalizes each objective within a group that shares one state, rewarding absolute coverage of the new program is the same as rewarding its gain over the state, so no separate gain term is needed.

Rollouts are single turn under the memoryless state, so the reward function calls the simulator and the trainer's in-rollout tool loop is not used. Multiple rounds come from the prompt buffer instead. After each step, one valid sample of each group is simulated into a new state and pushed back into the rolling buffer with its round number, up to $N$. The default is to push the worst valid sample, with a random valid sample as the alternative to compare in the smoke run. Pushing the best one would drift the buffer toward states near 100% coverage, where every sample in a group scores the same and the group gives no gradient, which is the opposite of LLM4Cov's finding that low coverage states teach the most. States at 100% on both models are pushed only after the switch to the compact stage.

### 6.5 Distillation study

LLM4Cov trained a 4B student from a 30B teacher (Qwen3-Coder-30B-A3B-Instruct). In their stage 0 the teacher sampled 87k direct and 87k agentic data points, of which 30k were kept to fine-tune the base student. Later stages paired student states with teacher transitions and finally used the student's own samples. The student ended above its teacher, by 5.3% in pass rate and 10.5% in average coverage.

Our setting differs in one way that shapes the study. TetraMAX is already an exact expert for vectors, which LLM4Cov did not have for testbenches, so a teacher model is not needed to supply correct programs. The teacher's job here is to guide the reasoning (decision D6b). TetraMAX decides what the program is, and the teacher explains why it works.

**Teacher.** Granite 4.2 30B (`ibm-granite/granite-4.2-30b`, public and not gated). It is a dense `GraniteForCausalLM` with 64 layers against the student's 40, at the same hidden size of 4,096. Its `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `special_tokens_map.json` are byte for byte identical to those of Granite 4.2 8B (checked by hash on 2026-11-04). Teacher text therefore drops into the student's chat format without retokenization, and token-level distillation on the student's own samples is possible as well as training on teacher text.

**Reasoning traces.** For each SFT row the teacher receives the state prompt, the target program and the simulator facts that the templates of Section 5.4 render. It writes the reasoning that leads from the state to the target. Two rules keep the trace learnable. The trace must be phrased as the student could reason before simulating, so claims about the target appear as predictions ("this pair should launch a rise on `n2`") that the simulator then confirms, never as quoted results. And every checkable claim (nets, gate paths, values under T0 and T1, detected faults) must pass `check_reasoning_trace`. A trace that fails is regenerated once and otherwise replaced by its template, and the fraction replaced is reported. This is the rationalization step of STaR with the answer as the hint, the same shape as the hint rationalization pipeline already in this branch (`scripts/star/rationalize.py`, merged from hard-faults).

The study tests whether this matters at equal student size and equal simulator calls, with three arms.

| Arm | Student data | Question |
|---|---|---|
| S | Sections 6.2 to 6.4 directly | baseline |
| R | the SFT targets of arm S with reasoning written by Granite 4.2 30B in place of templates, then the same RFT and GDPO | does teacher reasoning beat template reasoning |
| D | Granite 4.2 30B trained by Sections 6.2 and 6.3, then the student fine-tuned on its kept direct and agentic traces, then imitation and self stages as in LLM4Cov, then GDPO | does distilling a trained teacher beat training the student directly |

Arm R is the main use of the teacher and needs only inference. Its gate is the trace check rate on the rows of 50 training circuits, before the whole dataset is rewritten. In bf16 the teacher's weights take about 60 GB, so serving with tensor parallelism over the four A100 40 GB cards of the A100 host should fit, which Phase 3 verifies. A100 cards have no FP8 tensor cores, so the published FP8 variant is not assumed to help. Arm D needs a trained 30B model, which on this host means adapters, or the juno cluster. It is gated on two things: the teacher run zero shot on 50 validation circuits against random programs of equal length, and the result of arm R.

### 6.6 Alternation

The RFT driver (`scripts/rft/run_rft.py`) gains a schedule of phases. An RFT round is followed by a GDPO phase of a fixed number of steps, which starts from the round's checkpoint, and the next RFT round starts from the best GDPO checkpoint. Validation uses the same metric for both kinds of phase (Section 7), so best checkpoints and patience compare like with like. The switch from the grow stage to the compact stage is one more event in that schedule, and compaction rows enter the next stage-conditioned SFT at the same point.

## 7. Evaluation

**Benchmark.** The v4 test circuits after the size filter, with the v4 validation circuits for patience and checkpoint ranking. Each circuit runs for $N \in \{1, 2, 3, 5\}$ rounds, with five samples per circuit as in LLM4Cov.

**Metrics.**
- $`C_{\mathrm{sa}}`$ and $`C_{\mathrm{tf}}`$ of the best and the final program, and their test cycles. Coverage against test cycles is plotted with the reference and the compact reference on the same axes.
- Pass rate, the fraction of circuits where both coverages reach the reference program's coverage.
- Detection by difficulty band. For stuck-at faults the v4 bands apply, including `very_hard` and `random_never_detects`. Transition faults get bands from $`m_f`$ at the reference length. The claim that the model has learned the language of test rests on these bands, not on pooled coverage, because random vectors already find the easy faults.
- Response fidelity, invalid program rate, redundant entries and the fraction of `x` bits.

**Baselines**, each at the length of the program it is compared with:
- uniform random pair programs, the mean and the best of as many samples as the model gets
- alternating constants, pairs that switch every input from all zeros to all ones and back, the constant guard of this task
- the TetraMAX stuck-at ATPG program with X filled at random, cut or padded to the same length, as a stuck-at section, with consecutive vectors paired for the transition section
- the reference and the compact reference, as upper bounds
- base Granite 4.2 8B and Granite 4.2 30B zero shot with the same prompts

**Initialization check.** Replacing every T0 of the model's program with a random vector, keeping T1, and measuring the drop in $`C_{\mathrm{tf}}`$ shows whether the model has learned to set initial values or only finds launches by chance.

**Care bit check.** Filling every `x` of the model's program at random and measuring the rise in coverage shows whether the model leaves useful bits unspecified. A small rise means its don't cares are real don't cares.

**Statistics.** Cluster bootstrap over circuit groups for coverage differences, and paired McNemar tests on faults for detection differences, as in the v4 analysis.

## 8. Code changes

The v4 code paths stay as they are, and the new task lives in new modules beside them.

**data_preprocessing**
- `program_sim.py` and `scripts/tmax_program_fault_sim.tcl`: JSON to static and pair STIL views, program simulation, report data, top-off ATPG and compaction
- `program_dataset.py` and `run_program_dataset.sh`: reference and compact reference programs, random baselines on the length grid, row kinds and assembly with the v4 manifest
- tests beside the existing TetraMAX tests, including the mux probes of Section 2.2

**libatpgllm**
- `atpgllm/program/`: JSON parser and validator, prompt and state builder, report renderer, tool handler, reward profile `program` with the six objectives and the length schedule, and verifier
- `atpgllm/training/tools.py`: `_execute_tool` hard-codes the four v4 arguments, so the program tool is registered separately rather than by loosening that check
- `atpgllm/training/stream_buffer.py`: states pushed back into the rolling buffer
- `atpgllm/training/simulator_provenance.py`: fingerprint of the program Tcl script and adapter
- `atpgllm/training/fixed_eval.py` and `eval_report.py`: program metrics, length-matched baselines, initialization and care bit checks
- `scripts/rft/run_rft.py`: phase schedule with the stage switch, state selection, keep rule and pruning
- `.claude/skills/atpg-repos/scripts/check_contract.py`: the new symbols that libatpgllm imports from data_preprocessing

## 9. Plan

Each phase ends with a check that decides whether the next one starts.

**Phase 0, simulator (data_preprocessing).**
1. `program_sim` with both views. Check: the mux probes of Section 2.2 and the two reports of Section 3.4 reproduce exactly. Stuck-at first detections equal the v4 per-pattern detections from `tetramax_batch` on 100 circuits. Transition classes equal a Python emulation of the pair rule on `fast_fault_sim`, with and without `x`, on 100 circuits.
2. Fidelity against `run_simulation -update` on programs with planted errors of both kinds (a wrong value, and `x` over a known value).
3. Top-off ATPG from an external program in both models. Check: 100% test coverage on both models after top-off on 50 circuits, with the input program kept as an unchanged prefix.
4. Exact pruning. Check: removing redundant entries leaves both coverages unchanged on 100 circuits.
5. Load test with 16 concurrent sessions, to see whether transition simulation draws a separate license feature with fewer seats, and whether both views fit in one session.
6. Coverage formula. Check: our DT-only coverage and TetraMAX's report agree once PT is credited at one half.

**Phase 1, dataset (data_preprocessing).** Reference and compact reference programs, random baselines on the length grid, and rows for all circuits. Check: an audit that the references reach TetraMAX's ATPG coverage on both models, that the split equals the v4 manifest, and that every row's report is reproduced by replaying its program through the tool. Token counts, the size filter and statistics in the style of the v4 card.

**Phase 2, task code (libatpgllm).** Parser, prompts, tool, rewards and verifier. Check: unit tests, and a replay in which every SFT target scores 1 on `format` and `fidelity` and reaches the coverage stored in its row.

**Phase 3, baselines, teacher and SFT.** All baselines on validation and test first, so the bar is known before any training result, including Granite 4.2 30B zero shot. Then the teacher serving check and the trace gate on 50 training circuits, after which the teacher writes the reasoning of every SFT row. Then the SFT warm start of arms S and R. Check: valid programs and coverage above random at equal length on validation, reported by band, and the fraction of teacher traces that passed the fact check.

**Phase 4, RFT and GDPO.** A smoke run of one RFT round and a few GDPO steps, then the production schedule on the A100 host or juno, with the stage switch when validation coverage plateaus.

**Phase 5, distillation arm D.** Only if the zero-shot gate and arm R justify it and training the 30B fits the hardware.

**Phase 6, analysis.** Bands, initialization and care bit checks, the rounds curve, coverage against test cycles, and comparison with ATPG at equal test cycles.

## 10. Decisions

**Settled on 2026-11-04.**

| | Decision | Answer | Where in the design |
|---|---|---|---|
| D1 | Dataset name | `dataset-test-program-v1` | Section 5 |
| D2 | Transition encoding | explicit T0 and T1 pairs, independent of each other | Sections 2.2, 3.1, 3.3, 4 |
| D3 | Don't cares | `x` allowed in inputs and outputs | Sections 2.2, 3.3 |
| D4 | Budget | no cap, a reward that grows the program first and compacts it later | Sections 3.2, 6.4 |
| D6 | Start | fresh from the base model, with a distillation study | Sections 6.1, 6.5 |
| D6b | Teacher | Granite 4.2 30B, guiding the reasoning | Sections 5.4, 6.5 |
| D7 | Deliverable | best program of the episode | Section 3.5 |
| D9 | Format | JSON with `stuck-at` vectors and `transition` pairs, each vector with inputs and outputs | Section 3.3 |

**Still open.**

| | Question | Recommendation |
|---|---|---|
| D5 | Fault list for scoring and reporting | Uncollapsed for the coverage number, so it equals the industrial figure. The report lists one representative per equivalence class with its size, grouped by gate and capped. The collapsed list is the alternative if equivalent faults should count once. |
| D6a | Student model | Granite 4.2 8B base, the base of v4. |
| D8 | State | Latest program and its report, plus a one-line coverage history (Section 3.5). The best program so far is the alternative. |
| D10 | Stuck-at credit | Every vector the program applies, including T0 and T1, as a tester and an industrial flow count it. The stuck-at section then only tops off what the pairs miss, and on the mux it adds nothing. The alternative scores the stuck-at section alone. |
| D11 | Switch to the compact stage | When validation coverage plateaus under the driver's patience rule. The alternative is a fixed phase of the schedule. |
| D12 | Unit of length | Test cycles, with a pair counting as two (Section 3.2). The alternative counts entries. |
| D13 | Explicit reward for more vectors in the grow stage | None. Coverage already rewards every useful entry. The alternative is a bonus for useful entries, capped at the reference length and dropped at the switch (Section 6.4). |
| D14 | `excess` objective | Off in the first smoke run, compared against the run with it on. |

## 11. Risks

- **Random and constant programs are strong on small circuits.** The length-indexed weights, the length-matched baselines and the band breakdown address this, and the alternating-constants baseline is reported for every result.
- **The headroom is narrower than unfilled data suggests.** A filled stuck-at ATPG set already reaches 98.56% transition coverage on the probe circuit. The research claim must rest on coverage against random programs of equal length and on the hard bands, not on the gap to an unfilled stuck-at set.
- **The headroom figures come from a probe.** The figures in Section 2 come from one circuit and three random seeds. Phase 1 recomputes them over all circuits before any of them is quoted.
- **Don't cares are scored pessimistically.** A program rich in `x` loses coverage wherever an unknown reaches a site or an output. That is part of the skill, but it may slow early learning. SFT targets come from ATPG with `-fill X`, which still reached 100% transition coverage on the probe circuit.
- **Output bits dominate the token cost.** Each vector repeats every output, 93 of 125 bits on the probe circuit, and a pair repeats them twice. Large circuits will exceed the generation limit, and full rewrites in every round double the cost. Program edits instead of rewrites, which LLM4Cov avoided on purpose, are left for later.
- **The stuck-at section may be mostly redundant.** Under the credit rule of D10 the pairs already detect most stuck-at faults. This is correct test practice, but the evaluation must not read an empty stuck-at section as a failure.
- **Transition faults here are zero-delay transition faults.** They say nothing about path delay or timing slack, and the paper must say so.
- **Transition license under load and top-off in transition mode** are untested beyond single sessions (Phase 0).
- **juno.** Its TetraMAX module passed the stuck-at preflight, but transition simulation has not been run there.
- **Teacher cost.** Serving Granite 4.2 30B for arm R is untested on four A100 40 GB cards. Training it for arm D needs adapters or the juno cluster, which is why arm D is gated.
- **Hindsight in teacher traces.** The teacher sees the target program, so its reasoning can lean on facts the student could not know before simulating. The prediction rule and the fact check of Section 6.5 limit this, and arm S with template reasoning is the control.

## 12. Implementation (2026-11-04)

The open decisions were implemented with the recommendations of Section 10, because no answer had come yet: uncollapsed faults (D5), Granite 4.2 8B base as the student (D6a), the latest program with a coverage history line (D8), stuck-at credit over every applied vector (D10), the compact stage triggered by the patience rule (D11), test cycles as the unit of length (D12), no count bonus (D13), and `excess` off (D14). Only some alternatives are settings. The count bonus of D13 is `TMAX_PROGRAM_GROW_BONUS` (useful cycles capped at the reference length, grow stage only, 0 by default), `excess` is `TMAX_PROGRAM_EXCESS`, the student is `MODEL` in the configs, and the compact weight, rounds and patience are in the plan. The other alternatives need code: collapsed faults (the Tcl hard codes `-report uncollapsed`), a best-so-far state, stuck-at credit from the stuck-at section only, a switch at a fixed phase, and counting entries instead of cycles.

**data_preprocessing** (branch `test-program`)
- `program_format.py` holds the JSON format and its validation, the static and pair STIL views, the reader for TetraMAX STIL remapped by signal name, the system prompt, the state prompt and the tool schema. It has no TetraMAX dependency and is not named `test_*.py`, so pytest never collects it.
- `program_sim.py` and `scripts/tmax_program_fault_sim.tcl` run two TetraMAX sessions per program. The static view runs under the stuck-at model with `run_simulation -update`. The pair view runs under the transition model, with the mode set before the patterns are read. Each session fault simulates one pattern at a time, and a whole-program run checks that the union of the single-pattern detections equals it, so the independence the pruning relies on is verified on every call. The same module provides top-off ATPG (transition first, stuck-at second, `-fill X`, skipped when no fault remains), exact pruning, reverse-order compaction, the random pool and the miss rates on the length grid, and the report renderer.
- `program_dataset.py` builds `dataset-test-program-v1` per circuit, in resumable work files keyed by a fingerprint of the simulator and the builder. It writes the reference and compact reference, the random pool (four times the reference length in pairs, capped at 2,048) and the eight row kinds with templated reasoning. `assemble` writes parquet shards per split, `circuits/<source_module>.json` (fault lists, fixed weights at the reference length, miss rates on the grid) and `program_manifest.json`. Every target's responses are the good machine responses, and no target lowers either coverage of its state. Both properties are checked while building.
- `tests/test_program_format.py` has 19 unit tests and 4 licensed tests, which reproduce the mux reports of Section 3.4, pair independence, both kinds of response error, the empty program, top-off, the references and a circuit with no testable transition fault. The whole data_preprocessing suite passes with the licensed tests on (88 tests).

**libatpgllm** (branch `test-program`)
- `atpgllm/program/task.py` holds the record and message builders (the program argument is JSON text, which Granite 4.2 renders exactly as an object), completion parsing for JSON and Granite XML tool calls, the circuit store, the tool report and the next state.
- `atpgllm/program/reward.py` implements `TMAX_REWARD_PROFILE=program` with the objectives of Section 6.4. `compact` and `excess` are scored within each group, and invalid samples are never leaner than the worst valid one. The worst valid sample of each group is written to `<output_dir>/pushed_states/rank<r>.jsonl`.
- `atpgllm/program/episode.py` covers memoryless episodes with rejected calls fed back as text, metrics for the first N rounds, difficulty bands, state selection, the keep rule, and imitation and self rows with exact pruning.
- The v4 code path dispatches on `row_kind`. `ConversationExample` and `dataset_utils.record_tools` render program rows with the program tool. `training_code.py` uses the program reward with an empty tool table under the program profile, so rollouts stay single turn. `simulator_provenance` adds the `program_sim` fingerprint and the stage.
- `atpgllm/program/rationalize.py` and `scripts/program/rationalize_program.py` are the teacher pipeline of Section 6.5 (arm R, Granite 4.2 30B). The teacher sees the state, the target program and the simulator facts, and its trace is kept only if a checker accepts it. The checker requires that every fault name exists, that a sentence about one new entry claims only faults that entry detects, that every percentage and cycle count belongs to the state or the target, that every index exists, and that no result of simulating the new program is stated as known. A failing trace is retried once with its violations listed and otherwise replaced by its template, and the fallback rate is reported. All templated rows of the test dataset pass the checker on real simulator facts. The script has not run, and the 30B weights are not downloaded. Its gate is `--limit 50` on training circuits.
- `scripts/program/` holds `evaluate_program.py` (model episodes with the initialization and care bit checks, and the five baselines), `rft_round.py`, `build_phase_dataset.py`, `run_schedule.py` with `configs/program_v1_a100.json`, and the configs `sft_granite_4.2_8b_program_v1_a100.conf` and `grpo_granite_4.2_8b_program_v1_a100_tetramax.conf`.
- `tests/unit/test_program_task.py` has 20 tests with a fake simulator, covering the reward and its GDPO objective declaration, the synchronized stop, unequal groups, the grow bonus, generation seeds, the trace checker and the tool handed to both GRPO trainers. `tests/unit/test_program_integration.py` has 3 licensed tests that build a one-circuit dataset and run, on TetraMAX, the reward, scripted episodes, RFT rows, a phase dataset, the trace checker over every templated row and the teacher fallback. The full unit suite passes (445 tests, 6 skipped licensed tests, of which the 3 program tests pass with `RUN_TETRAMAX_TESTS=1`).

**Where the implementation departs from the text above**
- States pushed during a GDPO phase join the prompts of the next phase (`build_phase_dataset.py`), not the running phase. The rolling buffer is a pure function of its dataset and is verified by digest on resume, and its chunks are built on every rank independently. Injecting states during a phase would break both.
- The `compact` weight is constant within a phase and set by the plan, rather than ramped over steps, because the GDPO trainer fixes objective weights at launch.
- Difficulty bands come from the random miss rate at the reference length for both fault models (`easy` below 0.5, `medium` below 0.9, `hard` below 0.99, `very_hard` below 1, `random_never_detects` at 1). The v4 stem bands are not mapped onto pin faults.
- The templated reasoning names the faults each new pair or vector detects first, the edge it launches and the bits left as x. It does not yet name the gates on the propagation path that Section 5.4 lists (`fault_propagation_gates`), which the teacher is asked to add from the netlist.
- A simulator failure inside the reward marks `simulator_error_logonly`, so every rank stops together before the update, as v4 tools do. The program profile refuses to start unless `FAULT_SIM_BACKEND=tetramax`, which enables that synchronized stop. Groups of unequal size in one reward call are scored one sample at a time and logged.
- Every generation request gets its own seed (the base seed plus a running index), so several samples of one start state differ and a rerun repeats them.
- Circuits whose transition faults are all undetectable (outputs tied to constants, as in `344_keyboard` and `2868_top`) skip transition fault simulation, because TetraMAX refuses an all undetectable list.
- The fixed evaluation inside GDPO is off for this task. `run_schedule.py` evaluates every checkpoint with `evaluate_program.py` on the validation split instead.

**Measured on a 52-circuit sample** (stratified by size, 2026-11-04, 4 workers). All 52 circuits built without error. Building one circuit takes about 35 s below 600 testable stuck-at faults, about 60 s above, and 763 s for the largest (`3327_registerreaddecode_3`), 2,725 s in all, so the full 3,281 circuits need roughly 6 to 12 hours depending on how many of the 16 seats are free. Of 622 rows, 572 pass the builder's 60,000 character limit (92.0%). Their Granite 4.2 token counts have a median of 3,968, a p90 of 11,199, a p95 of 16,267 and a maximum of 25,545, and 16,384 tokens keeps 95.1% of them, so about 87.5% of all rows train at `MAX_MODEL_LEN=16384`, the ceiling the v4 A100 runs measured for 40 GB cards.

**End to end on CPU** (`scripts/program/smoke/`, Qwen2.5-0.5B-Instruct, TetraMAX, 2026-11-04). The GPUs of the A100 host were all busy with the v4 RFT run (round 8 SFT), so the whole loop ran on CPU with a small model instead.
1. SFT through `format_dataset_for_training` and TRL with assistant-only loss masked 353 of 1,426 tokens per row, and the loss fell from 0.83 to 0.08 in 40 steps.
2. `evaluate_program.py --backend hf` turned a model trained on the mux `direct` row into a valid program. TetraMAX scored it at 100% stuck-at and 100% transition in 12 cycles, against 92.9% and 55.7% for random programs of the same length. Random T0 vectors lowered transition coverage to 50%, and filling the x bits changed nothing.
3. `rft_round.py` produced an imitation row from a failed state (empty to 100/100) and dropped the row of a state already at full coverage, as the grow stage keep rule requires.
4. `build_phase_dataset.py` merged the selected state into the next phase's prompts.
5. One step of the repository's `ToolCallingGRPOTrainer` with the program reward scored the policy's own completions on TetraMAX inside the trainer (`sa` 1.0, `tf` 1.0, `format` 1.0, 12 cycles) through the GDPO path.

This run found two wiring bugs that the unit tests had missed, and both are fixed with regression tests. The reward did not declare its GDPO objectives, so the trainer would have summed components instead of normalizing them per group. And `training_code.py` gave the program tool to the dual adapter trainer only, while the single adapter trainer re-rendered prompts with the v4 tool. The small model reproduces a memorized program under greedy decoding but loops under sampling, so this run shows the wiring and says nothing about the method.

**Not run yet (as of 2026-11-04).** Nothing is committed. No SFT or GDPO with Granite 4.2 8B had run at this point. Section 13 records what changed afterwards.

## 13. Revision (2026-11-05): the student sees only the netlist

**Why.** The first teacher traces were written for rows whose prompt held a latest program and its report, so they read like "The latest program has 29 pairs ... I keep 29 of the 29 pairs". A student that is asked for a program from the netlist never sees such a program, so it cannot learn to reason that way. The user's rule is that the student is conditioned on the netlist alone and that its reasoning goes from the netlist to the test program. This replaces D8 (latest program as state) for training. Fault simulation stays as the reward and the RFT filter, and the model no longer reads reports of its own programs.

**Full build.** `dataset-test-program-v1` finished on all 3,281 circuits with no errors (37,443 rows). It is kept as the source of programs, fault lists, weights and miss rates.

**Netlist derivations** (data_preprocessing `program_derivation.py`). Every entry of a program is derived from the netlist by three valued simulation. The derivation covers the following.
- The fault the entry is written for, picked in the netlist's topological order among the faults the entry detects first.
- For a pair, why T0 sets the initial value at the site and which input drives it.
- The path from the site to an output in T1, with the side input values that let the difference through.
- The bits left as x, and the expected outputs.

Each derivation is checked against TetraMAX's good machine responses, and it is deterministic across hash seeds (stem and branch sites, port order and multi output cells are all sorted, with a test). Re-deriving 5,107 entries reproduced every one of them. On the derivation rows, the reasoning has a median of 1,097 tokens and a p95 of 4,729. Whole rows have a median of 4,468 tokens, and 93.3% fit 16,384.

**Netlist-only dataset** (`program_dataset.py netlist-only`, output `dataset-test-program-v1-netlist`). Every row's prompt is the netlist, its input and output order and "Write a complete test program for this netlist." Each distinct complete program of a circuit becomes one `direct` row with its derivation reasoning (`reasoning_source` `derivation`). These programs are the TetraMAX reference, the compact reference and the top-off programs of the earlier rows. On the 52-circuit sample this gives 321 training, 17 validation and 42 test rows, about 7.6 programs per circuit, and no reasoning that mentions a latest program, a report or a kept pair.

**Teacher.**
- **Granite 4.2 30B.** It did not pass. Zero shot from the netlist, 18 of 42 programs were valid, and their transition coverage was 48.9% against 57.7% for random programs of the same length. In the trace gate, 27.3% of rows fell back to the template, and its accepted traces leaned on the given facts.
- **gpt-oss-120b at high reasoning effort.** This is the teacher now, served by vLLM with the harmony format. The answer is read from the final channel.
- **Teacher prompt.** The teacher sees the netlist, the target program and its exact derivation. It is told to reason forward from the netlist as a model that sees only the netlist must, and never to mention an earlier program, a report, the derivation, these instructions or that the program was given.
- **Checker.** On top of the earlier checks, the checker rejects those mentions by pattern. It verifies every stated net value against the derivation.
- **Gate.** The gate (`runs/program_teacher/gptoss_gate.sh`, 50 training rows of the netlist-only sample) runs after the reasoning pilot's benchmarks on eng-tamale2. MXFP4 on A100 under vLLM 0.11.2 has not been tried yet.

**RFT and GDPO.**
- **Rounds.** Both are single round from the netlist (`TMAX_PROGRAM_ROUNDS=1`, `rft_round.py --netlist_only`, the `netlist_only` path of `run_schedule.py`).
- **RFT keep rule.** RFT keeps the best sample with the policy's own reasoning only if it meets three conditions:
  - its program is valid
  - every stated response is correct
  - it beats random programs of its own length on both coverages

  Otherwise RFT adds TetraMAX's reference program with its netlist derivation.
- **No pushed states.** The pushed states of Section 6.4 are not used.
- **Evaluation.** It starts each circuit once, from the netlist.

**Training fix.** Under DDP, PEFT loaded adapter weights with safetensors onto `cuda:0` on every rank, because `peft.peft_model.infer_device` returns the bare string `cuda`. `torch.cuda.set_device` alone did not change that (checked with a device probe). `_get_device_map` now also patches `infer_device` to `cuda:<local_rank>`, which fixed the out of memory crash of the reasoning pilot (W&B `go69rrkq`). The same patch is in `libatpgllm_hard-faults`.

**STaR order for the teacher and the policy** (`atpgllm/program/star.py`, `scripts/program/star_program.py`). A teacher shown the answer can hurt the student in three ways:
- **Leakage.** It cites what the student cannot see.
- **Post-hoc rationalization.** It writes values that do not follow from the inputs.
- **Answer-specific bias.** It copies one of the many programs that would work.

So the hint comes last, as in the hard-faults RFT (`scripts/star`, `--escalate`).
1. **No hint.** Every circuit is attempted four times from the netlist alone, with no tool. The teacher answers with its reasoning and then the program in a JSON block. A sample succeeds when all of these hold:
   - its program is valid
   - every stated output is the good machine response
   - it beats random programs of its own length on both coverages
   - its reasoning passes the trace checker against a simulation of its own program
2. **Targets hint.** Only circuits that every unhinted sample failed get the least revealing hint. That is the faults and propagation gates of the TetraMAX reference, without a single bit value.
3. **Full rationalization.** Only circuits that still failed get the rationalization prompt (the reference with its exact derivation).
4. **Derivation fallback.** A circuit that fails all three keeps its algorithmic derivation rows.

Every stored row has the netlist-only prompt, so the hint is removed. `reasoning_source` records the step: `teacher_unhinted`, `teacher_hinted_targets`, `teacher_hinted_full` or `derivation`. The gate reports the share of circuits solved without a hint. The netlist RFT round uses the same order for the policy (`--hint_modes none,targets`), with the reference imitation as its fallback.

**Checker changes for post-hoc claims.**
- **Simulated values.** Stated net values are checked against a three valued simulation of every net in every frame of the entry, not only the derivation's path.
- **Carry-forward.** A sentence that names no entry continues the last entry and frame named on its line.
- **Leak phrases.** The checker also rejects "as given", "the hint", "expected pattern", "arrive at" and "target program".

On the 380 derivation rows of the sample this gives no false value rejections. When one stated value per row is flipped, the checker catches 296 of 300. The four misses flipped the polarity in "Stuck at 0", which is not a net value.

**Two fixes found by the audit.**
- **Pair labels.** A pair used for a stuck-at fault was written as "Pair k = bits", which did not say which of its vectors was meant. In the short form it was even called "Stuck-at vector k". It now reads "Pair k is used for a stuck-at fault: its T1 = bits", and the derivation records the frame.
- **System prompt.** The netlist-only rows used the original system prompt, which says to read a report. They now use `NETLIST_SYSTEM_PROMPT`, which asks for one call with the complete program.

`program_dataset.py relabel` applies both fixes to datasets built before them, and its result equals a fresh render.

**Full netlist-only dataset** (built 2026-11-05 01:33, relabelled, audited with `runs/program_v1_tamale2/audit_netlist.py`).
- **Underived rows dropped.** 272 rows derived no entry: 244 train, 5 validation and 23 test. They come from 42 circuits whose outputs are tied to constants, where an all-x vector detects every fault and no input excites one. The reasoning only stated the program, so these rows were dropped (`relabel --drop-underived`), and the builder now skips such programs. Teaching the derivation about tied outputs would bring them back.
- **What remains.** 21,604 train rows over 2,776 circuits, 1,369 validation rows over 178, and 1,973 test rows over 259, about 8 programs per circuit.
- **Audit result.**
  - **Prompts and reasoning.** No prompt holds a program and no system prompt mentions a report. No reasoning leaks, no reasoning uses sequential vocabulary, and no pair's vector lacks its frame.
  - **Re-derivation.** 1,000 re-derived rows per split reproduce reasoning and derivations exactly.
  - **Tokens.** The median row is 3,865 tokens in train, with reasoning at a median of 2,175 and a p95 of 5,285. At 16,384 tokens, 96.8% of train rows fit, 95.1% of validation rows and 94.5% of test rows.
  - **Coverage.** 1.5% of train rows have lower coverage than the circuit's reference.

**Reference against random.** In 2 of the 52 sample circuits, the TetraMAX reference has lower transition coverage than random programs of its length (94.98% against 98.83%, and 97.59% against 98.98%). The success rule above therefore rejects the reference itself there.

**State on 2026-11-05.**
- **Netlist-only build.** It is running.
- **Program SFT and RFT↔GDPO schedule.** It is held (`runs/program_v1_tamale2/HOLD`) until the gpt-oss gate result has been reviewed.
- **Tests.** The program unit tests (20) and licensed integration tests (3) pass under the netlist-only rules.
- **Commits.** Nothing is committed.
