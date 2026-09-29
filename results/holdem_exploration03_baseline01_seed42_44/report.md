# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 5 | 100 | +1.050 | -0.214 | -2.785 | -0.949 | -1.062 |
| 43 | 15 | 300 | +0.635 | -0.318 | -3.851 | -0.866 | -1.567 |
| 44 | 20 | 400 | +1.464 | -0.433 | -4.774 | -1.034 | -1.711 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +1.050, call_check -0.322, aggressive -3.803, hand_aware -0.950, checkpoint:holdem_deep_cfr_seed42/average_policy.pt -1.447.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
