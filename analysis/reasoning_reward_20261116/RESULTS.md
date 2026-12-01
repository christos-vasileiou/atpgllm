# Exploit suite for the reasoning objective (2026-11-16)

Branch `reasoning-reward` (36b078b). Scorer `atpgllm/llm/reasoning_reward.py`, run with
`exploit_suite.py` on stored RFT v4 slots without hints. Each attempt's first call turn is
scored as written ("honest") and with its text replaced by each variant. CPU only, the tool
response table of the first call is the reference.

| Variant | RFT round 14 samples (4,000) | Round 11 greedy val (296) |
|---|---|---|
| Honest, as written | 0.114 (79% score 0) | 0.097 (80% score 0) |
| Honest, attempts with a checkable claim | 0.331 (n 1,372) | |
| Same nets, random values | 0.296 | 0.226 |
| Stock sentence | 0.000 | 0.000 |
| Restated input vector | 0.000 | 0.000 |
| 3 random cone nets, random values | 0.480 | 0.504 |
| 3 random cone nets, all 0 | 0.440 | 0.407 |
| 20 random cone claims | 0.484 | 0.471 |
| 3 true values of gates fed by inputs only | 0.888 | 0.857 |

Other facts (round 14): 69% of attempts make no checkable claim; claim truth when they do is
0.537. Within the same problem, detecting attempts score higher on reasoning than failing
ones (0.141 against 0.098, higher in 123 problems, lower in 95).

Reading:
- The guards hold: the stock sentence and restated inputs score 0.
- Random claims beat honest reasoning as written, because most attempts state no internal
  value. Early in training the objective mostly pays for stating three values at all.
- On the nets the model does claim, its values beat random only slightly (0.331 against 0.296).
- Full credit is reachable by evaluating gates fed directly by inputs. Those values are true,
  but nothing requires depth or the propagation path.
