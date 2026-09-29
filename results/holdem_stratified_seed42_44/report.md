# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20 | 400 | +1.118 | -0.147 | -3.889 | -1.010 | -1.819 |
| 43 | 20 | 400 | +1.218 | -0.433 | -3.744 | -0.871 | -1.089 |
| 44 | 15 | 300 | +0.352 | -0.329 | -4.138 | -0.959 | -1.708 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +0.896, call_check -0.303, aggressive -3.924, hand_aware -0.947, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -1.539.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
