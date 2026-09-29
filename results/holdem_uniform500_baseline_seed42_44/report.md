# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20 | 400 | +1.073 | -0.276 | -5.580 | -0.966 | -1.875 |
| 43 | 5 | 100 | +0.855 | -0.290 | -5.349 | -0.891 | -2.018 |
| 44 | 20 | 400 | +0.694 | -0.206 | -3.347 | -0.601 | -1.071 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +0.874, call_check -0.258, aggressive -4.759, hand_aware -0.819, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -1.654.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
