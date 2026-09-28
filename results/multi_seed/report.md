# Kuhn DQN: 5-seed benchmark

Each run trained a DQN for 30,000 hands against random play, then for 30,000 additional self-play hands. The self-play checkpoint was selected by the predeclared worst-case, random-payoff, initial-payoff tie-break rule. All payoffs below enumerate the full Kuhn tree, so there is no hand-sampling error. Variation across rows reflects different training seeds.

Exploitability is the mean loss relative to Kuhn's seat-specific game values when a best responder adapts to the agent. Lower is better; zero is equilibrium.

## Selected self-play checkpoint

| Seed | Selected step | Random initial → selected | Equilibrium initial → selected | CFR initial → selected | Exploitability initial → selected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 10,000 | +0.458 → +0.208 | -0.069 → +0.000 | -0.060 → -0.001 | +0.333 → +0.167 |
| 43 | 10,000 | +0.458 → +0.208 | -0.069 → +0.000 | -0.061 → -0.001 | +0.417 → +0.167 |
| 44 | 25,000 | +0.458 → +0.292 | -0.069 → -0.028 | -0.061 → -0.028 | +0.417 → +0.167 |
| 45 | 20,000 | +0.458 → +0.292 | -0.069 → -0.028 | -0.061 → -0.028 | +0.417 → +0.167 |
| 46 | 5,000 | +0.458 → +0.208 | -0.069 → -0.083 | -0.060 → -0.078 | +0.333 → +0.167 |

| Metric | Initial mean ± seed SD | Selected mean ± seed SD | Mean paired change | Improves in |
| --- | ---: | ---: | ---: | ---: |
| vs_random | +0.4583 ± 0.0000 | +0.2417 ± 0.0456 | -0.2167 | 0/5 |
| vs_equilibrium | -0.0694 ± 0.0000 | -0.0278 ± 0.0340 | +0.0417 | 4/5 |
| vs_cfr | -0.0604 ± 0.0003 | -0.0275 ± 0.0311 | +0.0330 | 4/5 |
| exploitability | +0.3833 ± 0.0456 | +0.1667 ± 0.0000 | -0.2167 | 5/5 |

## Fixed final checkpoint

Every final checkpoint is taken after exactly 30,000 additional self-play hands. No checkpoint selection is applied here.

| Seed | Random initial → final | Equilibrium initial → final | CFR initial → final | Exploitability initial → final |
| ---: | ---: | ---: | ---: | ---: |
| 42 | +0.458 → +0.125 | -0.069 → +0.000 | -0.060 → -0.000 | +0.333 → +0.250 |
| 43 | +0.458 → +0.125 | -0.069 → +0.000 | -0.061 → -0.000 | +0.417 → +0.250 |
| 44 | +0.458 → +0.208 | -0.069 → +0.000 | -0.061 → -0.001 | +0.417 → +0.167 |
| 45 | +0.458 → +0.125 | -0.069 → +0.000 | -0.061 → -0.000 | +0.417 → +0.250 |
| 46 | +0.458 → +0.208 | -0.069 → +0.000 | -0.060 → -0.001 | +0.333 → +0.167 |

| Metric | Initial mean ± seed SD | Final mean ± seed SD | Mean paired change | Improves in |
| --- | ---: | ---: | ---: | ---: |
| vs_random | +0.4583 ± 0.0000 | +0.1583 ± 0.0456 | -0.3000 | 0/5 |
| vs_equilibrium | -0.0694 ± 0.0000 | +0.0000 ± 0.0000 | +0.0694 | 5/5 |
| vs_cfr | -0.0604 ± 0.0003 | -0.0005 ± 0.0003 | +0.0600 | 5/5 |
| exploitability | +0.3833 ± 0.0456 | +0.2167 ± 0.0456 | -0.1667 | 5/5 |

A positive change means more chips for the first three metrics. For exploitability, a negative change is an improvement. The selected snapshots were chosen using best-response and random-play results, so those gains are in-sample selection outcomes; the fixed final checkpoints give a separate view. Equilibrium and CFR are fixed comparison policies. A zero seat-balanced payoff against equilibrium does not imply an unexploitable strategy: gains in one seat can cancel losses in the other, and best response tests a different opponent. 5 seeds show variability but do not establish broad generalization beyond Kuhn or this training setup.

See `summary.json` for per-seat values and all checkpoint paths.
