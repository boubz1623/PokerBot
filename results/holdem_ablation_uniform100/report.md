# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 5 | 100 | +2.082 | -0.408 | -2.032 | -1.148 | -0.376 |
| 43 | 5 | 100 | +3.966 | -0.204 | -2.050 | -1.595 | +0.871 |
| 44 | 5 | 100 | +1.772 | -0.308 | -2.813 | -1.153 | -0.351 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +2.607, call_check -0.307, aggressive -2.299, hand_aware -1.298, checkpoint:holdem_deep_cfr_seed42/average_policy.pt +0.048.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
