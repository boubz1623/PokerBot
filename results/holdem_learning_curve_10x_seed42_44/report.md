# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20 | 4000 | +2.131 | -0.514 | -3.227 | -1.039 | +0.080 |
| 43 | 15 | 3000 | +1.769 | -0.263 | -2.367 | -1.230 | -0.002 |
| 44 | 20 | 4000 | +2.095 | -0.261 | -2.897 | -1.421 | +0.029 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +1.998, call_check -0.346, aggressive -2.830, hand_aware -1.230, checkpoint:holdem_deep_cfr_seed42/average_policy.pt +0.036.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
