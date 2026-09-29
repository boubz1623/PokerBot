# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 5 | 100 | +1.489 | -0.250 | -2.359 | -0.923 | -0.915 |
| 43 | 10 | 200 | +1.830 | -0.150 | -2.161 | -1.306 | -1.069 |
| 44 | 15 | 300 | +4.606 | -0.588 | -3.698 | -1.907 | -0.525 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +2.642, call_check -0.329, aggressive -2.739, hand_aware -1.379, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -0.837.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
