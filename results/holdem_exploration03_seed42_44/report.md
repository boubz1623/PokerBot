# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20 | 400 | +1.300 | -0.369 | -4.518 | -1.520 | -1.893 |
| 43 | 5 | 100 | +0.888 | -0.367 | -4.444 | -1.222 | -1.899 |
| 44 | 15 | 300 | +1.023 | -0.357 | -6.008 | -1.383 | -2.406 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +1.071, call_check -0.364, aggressive -4.990, hand_aware -1.375, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -2.066.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
