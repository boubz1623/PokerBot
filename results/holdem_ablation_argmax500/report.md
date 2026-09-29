# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20 | 400 | +1.396 | -0.306 | -2.468 | -1.099 | -1.437 |
| 43 | 20 | 400 | +1.808 | -0.132 | -1.838 | -0.943 | -0.936 |
| 44 | 10 | 200 | +2.069 | -0.285 | -3.590 | -1.030 | -0.402 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +1.758, call_check -0.241, aggressive -2.632, hand_aware -1.024, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -0.925.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
