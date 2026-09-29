# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20 | 4000 | +0.826 | -0.484 | -2.204 | -1.084 | -0.358 |
| 43 | 15 | 3000 | +0.834 | -0.509 | -1.548 | -0.995 | -0.384 |
| 44 | 20 | 4000 | +0.526 | -0.303 | -3.085 | -1.048 | -1.317 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +0.729, call_check -0.432, aggressive -2.279, hand_aware -1.042, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -0.686.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
