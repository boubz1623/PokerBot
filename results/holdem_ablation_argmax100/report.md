# Hold'em sampled Deep CFR learning curve

Policies are selected using validation deals by maximizing the worst non-random opponent payoff. Test deals use a separate seed. All values are net chips per hand; higher is better. This is a fixed-opponent evaluation, not exploitability.

| Seed | Selected iteration | Traversals/player | random | call_check | aggressive | hand_aware | earlier policy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 15 | 300 | +4.345 | -0.321 | -2.191 | -2.005 | +0.270 |
| 43 | 5 | 100 | +2.280 | -0.262 | -2.256 | -1.153 | +0.007 |
| 44 | 10 | 200 | +5.430 | -0.333 | -2.219 | -2.123 | +0.926 |
| Earlier policy | — | — | +2.721 | -0.409 | -3.973 | -0.950 | -0.397 |

Mean across seeds: random +4.018, call_check -0.305, aggressive -2.222, hand_aware -1.760, checkpoint:holdem_deep_cfr_seed42/average_policy.pt +0.401.

The [learning-curve plot](learning_curve.png) shows each seed and their mean at common traversal budgets. Per-checkpoint validation intervals and per-seed held-out intervals are in `summary.json`.
