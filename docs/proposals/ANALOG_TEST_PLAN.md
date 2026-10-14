**From the language of digital test to analog test: feasibility and plan**

Prepared 14 October 2026 on branch `research-roadmap`. This is a plan, not a report. Facts about tools and libraries were checked on that date on the local hosts and on juno. Literature claims are marked where they still need checking before citation.

**1. What changes when the circuit is analog**

The digital project works because of four properties: a discrete fault model (single stuck-at), an exact and cheap verifier (TetraMAX), a binary outcome (detected or not), and a stimulus that is a short bit string. Analog test has none of them.

| Property | Digital (today) | Analog |
|---|---|---|
| Fault model | stuck-at on a net, a finite list from the netlist | transistor-level defects (shorts and opens at device terminals, bridges between nets, parametric shifts). IEEE 2427-2025 now standardises how to count their coverage. |
| Verifier | one fault simulation, milliseconds | SPICE per defect, per analysis, per Monte Carlo sample, from milliseconds (DC) to minutes (long transients) |
| Outcome | the faulty output differs from the good output | a measurement falls outside the band that fault-free circuits occupy under process variation. Detection is statistical and costs yield when the band is tight. |
| Stimulus | an input vector of 0, 1 and x | a test program: which analyses (DC, AC, transient), which inputs and supplies, with what waveform, which nodes or pins to measure, and the pass band |
| Cost of a test | one pattern | test time on a tester, which differs by orders of magnitude between a DC point and a long transient |
| Search space | $2^n$ vectors | continuous and structured, with no ATPG equivalent that proves a test exists |

The last row is the opportunity. Digital ATPG is solved by deterministic algorithms, so a language model has to argue for complementarity. Analog test generation has no such algorithm. Industry practice is to measure specifications or reuse functional tests and then report coverage with a defect simulator. A model that proposes a cheap test program for a given defect list, and learns from a simulator what exposes each defect, addresses a gap that has no strong automated baseline. The search on 14 October 2026 found LLM work on digital testbench stimulus (LLM4DV, LLM4Cov, coverage-driven DPO for Verilog) and on analog netlist generation (AnalogCoder, Masala-CHAI, AMSNet), but nothing that combines a language model, analog stimulus generation and defect coverage. The closest prior art is machine-learning analog test (alternate test, and the Stratigopoulos and Makris line of work on low-cost ML analog/RF testing), which learns to predict specifications or pass/fail from cheap measurements but does not generate the stimulus. *Verify these citations before use.*

**2. When to move: readiness gates**

Analog work should start in earnest only when the digital pipeline gives it something to stand on. Each gate below is a yes or no question with evidence already produced by the digital work. Stage 0 (section 3) can start in parallel, because it reuses the digital setup and is cheap.

| Gate | Question | Evidence that answers it |
|---|---|---|
| G1 Infrastructure | Can we train a 30B MoE across nodes and serve it for RL? | Rungs 0 to 4 of `docs/MOE_MULTINODE.md` (branch `moe-multinode`) pass on juno |
| G2 Learning signal | Does RL with a simulator in the loop improve on SFT, on held-out circuits, for hard faults? | The TCAD results on the fixed evaluation manifest, stratified by fault difficulty |
| G3 Iterative tool use | Does the model use simulator feedback to repair a failed attempt? | Stage C/D on `graph-modality`: retry success rate above the single-shot rate at equal budget |
| G4 Learned reward | Can a surrogate stand in for most simulator calls without the policy exploiting it? | The gates in `REWARD_MODEL_OPTIONS.md` section 4, on digital faults |
| G5 Analog data | Can we produce analog defect labels fast enough to train on? | The Stage 0 pipeline sustains its target throughput (section 3) and the labels agree with a second simulator on a sample |

G3 and G4 matter most. Analog test generation is inherently iterative, because the model must choose a measurement, see what it reveals, and refine. It also cannot afford a simulation per rollout. If G3 fails on digital faults, where feedback is exact and cheap, it will fail on analog. If G4 fails, analog RL is limited to small circuits.

A reasonable decision rule is to commit to Stage 1 (section 3) when G1, G3 and G5 pass and G4 passes at least as a screen. G2 is needed for the digital paper, not for starting analog.

**3. Stages**

*Stage 0. Cell-aware defects inside the ASAP7 cells we already use.* This is the bridge from digital to analog test.

* The digital dataset is built on `asap7sc7p5t_28` (RVT). The same library on disk (`/proj/cad/library/asap7/asap7sc7p5t_28`) has transistor-level CDL netlists for every cell (208 subcircuits in the RVT file), parasitic-extracted SPICE (`CDL/xAct3D_extracted`), GDS and Calibre decks. The BSIM-CMG HSPICE models are in `asap7_pdk_r1p7/models/hspice` (TT, FF, SS).
* Defects: for every transistor, terminal shorts (drain-source, gate-drain, gate-source) and opens, plus bridges between internal nets. These are the standard cell-aware defect types and are within IEEE 2427's scope. Shorts and opens are modelled as resistors, and the resistance values come from the standard's guidance or from a sweep.
* Detection: simulate each defective cell for every input pattern (static), and for every pattern pair for delay-type defects. A defect is detected by a pattern if the output crosses the logic threshold differently from the good cell, or if its delay exceeds a margin. The result is a per-cell defect detection table, the same object commercial cell-aware ATPG consumes.
* What the model learns: given a gate-level netlist and a defect inside one cell instance, produce a vector (or vector pair) that applies the required local pattern at that cell and propagates the effect. It is the existing task with a richer fault model. The tool, parser, reward and graph encoder change little, and only the simulator behind the tool gains a SPICE-derived table.
* Cost: about 200 cells times a few hundred defects times at most 64 static patterns is a few million tiny SPICE runs, which takes hours on juno's CPU partition (83 nodes with 64 cores each).
* Why first: it exercises defect modelling, SPICE automation, Monte Carlo bands and detection thresholds while the stimulus stays digital. That separates "can we produce analog labels" (G5) from "can the model design analog stimuli" (Stage 1).

*Stage 1. Small analog blocks.*

* Circuits: current mirrors, differential pairs, five-transistor and two-stage OTAs, comparators, bandgap references, LDOs, R-2R and current-steering DACs, and later SAR ADC subblocks. Start from topologies in open collections (AMSNet, Masala-CHAI's textbook netlists) and generate sizing variants automatically.
* Process: SKY130 for realistic analog (open PDK, statistical mismatch models, resistors and capacitors). It is not installed here, so install it through open_pdks. Use ASAP7 only for the cell work of Stage 0, since it is a digital predictive PDK.
* Defects: the same transistor-level types plus passive opens and shorts, with likelihood weights. These are uniform at first and weighted by layout critical area later.
* Detection: a measurement is outside the band $[\mu - k\sigma, \mu + k\sigma]$ of the fault-free circuit under Monte Carlo, where $\mu$ and $\sigma$ are the fault-free mean and standard deviation of that measurement and $k$ trades defect coverage against yield loss.
* Task: given the circuit and a target defect (or a defect list), propose a test program that detects it at minimal test time.

*Stage 2. Mixed-signal and hierarchy.* ADCs, PLLs and LDO-plus-load systems, with behavioural models (Verilog-A or Verilog-AMS through Xcelium with Spectre) for everything except the block under test. This needs hierarchical defect simulation and is out of scope until Stage 1 results exist.

**4. Problem formulation for Stage 1**

A problem is $(C, d, \mathcal{M})$: a circuit netlist $C$, a target defect $d$ (or a weighted list), and a menu $\mathcal{M}$ of allowed analyses and measurement points. The model emits a test program $T$, a short list of steps. Each step has an analysis (DC operating point or sweep, AC sweep, transient), a stimulus (supply and input levels, a sine, a step, or a piecewise linear waveform with a bounded number of points), and one or more measurements written as `.measure` expressions (gain, bandwidth, offset, supply current, settling time, output level at a time).

The simulator returns, for each measurement $m$ in $T$, the fault-free band from Monte Carlo and the defective value. Defect $d$ is detected by $T$ if any of its measurements leaves its band. The reward has four parts.

* detection of the target defect (or likelihood-weighted coverage of a list),
* yield loss, the fraction of fault-free Monte Carlo samples that $T$ would reject (a penalty),
* test time from a simple cost model per analysis type (a penalty),
* format and validity (the program parses, every parameter is inside its allowed range, and the simulation converges).

The fault-free bands depend only on $(C, T)$, not on the defect. They are computed once per distinct program and cached, which removes most of the Monte Carlo cost from the training loop.

**5. Inputs and outputs: how the model sees stimuli and responses**

Raw waveforms must not go into the token stream. A transient with thousands of points would dominate the context and teach nothing a few numbers cannot carry. The interface follows the digital `fault_simulation_tool`:

* **Call.** The model calls `analog_simulation_tool` with a JSON test program as in section 4. Parameters are typed and bounded (frequencies, amplitudes, number of PWL points, simulated time). Out-of-range values are rejected with a message, the way malformed vectors are today.
* **Result.** A table with, per measurement, the fault-free band ($\mu$, $\sigma$, $k$), the defective value, and the verdict, in engineering notation with three significant digits and explicit units. Optionally it includes a few derived features of a waveform (overshoot, settling time, THD) when the step asks for them.
* **Operating point.** A `.op` step returns, per transistor, its region (cutoff, triode, saturation), $V_{GS}$, $V_{DS}$ and drain current. This is the analog counterpart of the good-machine and bad-machine snapshot, and it is the most useful context for reasoning about a defect.

Waveform images are a possible ablation. A vision language model could read a plot instead of features. That is the only place where a model like Cosmos3-Nano's reasoner tower (text plus image or video in, text out) could matter, and the comparison should be made against numeric features before building on it.

**6. Representing analog knowledge**

* **Text.** The SPICE netlist itself, with device sizes and models, and a short summary of the topology.
* **Graph.** A device-level heterogeneous graph: transistor, passive and net nodes, with edges labelled by terminal role (gate, drain, source, bulk, passive terminal). Analog circuits have feedback, so the DAG GIN encoder of the digital graph modality does not apply directly. A relational message-passing network or a graph transformer over this typed graph is the natural replacement, plugged into the same Q-Former and projector stack (`atpgllm/multimodal`).
* **Node features from simulation.** The fault-free operating point (region, bias currents and voltages, $g_m$) attached to each device node. This puts circuit behaviour into the encoder input, not only structure.
* **Structure labels.** Subcircuit recognition (current mirror, differential pair, cascode, compensation network) by rule-based matching on the device graph, used as auxiliary pretraining targets for the graph encoder and as tags in the text.
* **Pretraining corpora.** Netlist literacy from AMSNet and Masala-CHAI (about 7,500 textbook schematics converted to SPICE netlists). Check their licences before training on them.

**7. Teaching analog reasoning**

The curriculum mirrors the digital one, where SFT on verified traces is followed by RL with the simulator.

1. **Netlist literacy.** Identify the topology, the signal path, and the expected operating region of each device. Labels come from structure recognition and `.op` results.
2. **Defect effect.** Given a defect, predict which measurements move and in which direction. Labels come from simulating each defect for a fixed battery of measurements. A trace reads like "the drain-source short on M3 removes the mirror's output resistance, so the DC gain drops and the offset grows", generated from templates and checked against the simulated numbers. LLM-written rationales are allowed only if every number in them matches the simulation.
3. **Stimulus design.** Choose the cheapest measurement that separates the defective value from the fault-free band. The SFT target is the cheapest detecting program found by search over the measurement battery (a greedy set cover over defects, weighted by test time), which is the analog counterpart of the ATPG vector.
4. **Iterative tool use.** Multi-turn trajectories in which a first measurement fails to separate, and the model reads the result and changes the stimulus. These are built the same way as the Stage C retry examples.
5. **RL.** GRPO or GDPO with the section 4 reward. Simulate through a seat-limited service as with TetraMAX, and use the surrogate of `REWARD_MODEL_OPTIONS.md` as a screen once G4 holds.

**8. Which model**

* **Language backbone.** A text MoE from the `moe-multinode` work. Qwen3-30B-A3B runs on the current stack. Nemotron 3 Nano adds a 1M token context and reasoning and tool use training, at the cost of a separate environment. Long SPICE netlists and multi-turn tool results favour long context.
* **Graph modality.** The `graph-moe` stack with the device-level encoder of section 6 replacing the gate-level DAG encoder.
* **Cosmos3-Nano.** Not recommended as the backbone. Its card describes a Mixture-of-Transformers built for physical AI, combining a reasoner tower over text, images and video with a diffusion generator for video, audio and robot actions. No fine-tuning recipe is published, and serving needs vLLM 0.21 with a plugin. Its only plausible role is the waveform-as-image ablation in section 5.

**9. External tools to plug in**

| Need | Available now | Notes |
|---|---|---|
| SPICE | HSPICE W-2024.09-SP2 on juno (`module load synopsys/W-2024.09`, licence server `engdmv`). Spectre 25.10 (with APS and AMS), HSPICE vO-2018.09 and XA locally. | Licence seats bound throughput the way TetraMAX seats do. Count the seats before sizing the data run. |
| Open-source SPICE | none installed | ngspice or Xyce would remove the seat limit for dataset generation. Check that they read the ASAP7 BSIM-CMG models (ngspice through compiled Verilog-A models) and SKY130 before relying on them. Cross-check a sample against HSPICE (gate G5). |
| Mixed-signal | Xcelium 25.09 with Spectre locally | Stage 2 only |
| Defect injection | none | Write our own, following IEEE 2427 defect definitions. Commercial options are Cadence Legato Reliability (analog defect analysis on Spectre), Synopsys PrimeSim Custom Fault and Siemens Tessent DefectSim, if the university holds licences. |
| Layout likelihood | ASAP7 GDS and Calibre decks on disk | Critical-area weighting of defects for Stage 0. Later, for Stage 1, only if layouts exist. |
| Monte Carlo | SKY130 statistical models | ASAP7 ships corners only, so Stage 0 bands come from corners or from our own parameter perturbations. |

**10. Where and how to build the dataset**

* **Code.** A new same-name branch pair, `analog-defect-sim`, in data_preprocessing (producer: netlist parsing, defect injection, simulation service with a seat pool modelled on `tetramax_service.py`, measurement extraction, dataset writer with `circuit_split` manifests) and in libatpgllm (consumer: `analog_simulation_tool`, parsers, reward and evaluation). This follows the branch model in the `atpg-repos` skill. Neither branch exists yet.
* **Compute.** SPICE is CPU work. Run it on juno's `normal` partition (83 nodes with 64 cores) and keep the H200 nodes for training.
* **Splits.** Hold out whole topologies, not only sizing variants, so that held-out results measure generalisation to new circuits. This is the analog version of circuit-disjoint splits.
* **Rows.** `(circuit_id, topology, netlist, defect, defect_likelihood, test_program, measurements_good_band, measurements_defective, detected, yield_loss, test_time)`, plus the operating point of the fault-free circuit.
* **Baselines,** needed for any paper. Random test programs from the same menu, the full specification test set (what industry runs), greedy set cover over a fixed measurement battery (the oracle-like baseline the SFT targets come from), and an alternate-test style ML classifier on a fixed cheap stimulus.

**11. Risks**

* **Convergence.** Hard shorts make SPICE fail to converge. Count failures as a separate outcome, never as detected, and tune the defect resistances.
* **Defect resistance values.** Results depend strongly on them. Sweep them and report sensitivity, following IEEE 2427's handling.
* **Monte Carlo cost.** Caching bands per test program (section 4) is essential. Without it, Stage 1 RL is not affordable.
* **ASAP7 realism.** It is predictive, not a foundry PDK. That is acceptable for Stage 0 cells and the reason Stage 1 uses SKY130.
* **Evaluation honesty.** Coverage must always be measured by SPICE on held-out topologies, never by the surrogate.

**12. First concrete steps**

1. Count HSPICE seats on `engdmv` and check whether Legato, PrimeSim Custom Fault or DefectSim are licensed.
2. Build ngspice (or Xyce) on juno, simulate one ASAP7 inverter and one NAND2 from the CDL with the BSIM-CMG models, and compare against HSPICE.
3. Write the Stage 0 defect injector for one cell family, produce its detection table, and check a few entries by hand.
4. Decide on Stage 1 after G1, G3, G4 (as a screen) and G5 have answers.
