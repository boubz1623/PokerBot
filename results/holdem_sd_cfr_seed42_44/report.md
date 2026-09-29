# Single Deep CFR Hold'em comparison

Both policies in each seed use the same training run. The final iteration was fixed before testing. Each comparison uses the same paired deals and independently seeded opponent copies. Values are chip-per-hand differences (Single Deep CFR minus the named reference). Positive favors Single Deep CFR.

| Seed | Reference | random | call_check | aggressive | hand_aware | checkpoint:holdem_deep_cfr_seed42/average_policy.pt |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | distilled | -0.805 | -0.064 | +0.225 | +0.009 | +0.693 |
| 42 | earlier | -1.923 | -0.048 | -0.484 | +0.132 | -1.056 |
| 43 | distilled | -0.241 | -0.129 | -0.673 | -0.076 | -0.463 |
| 43 | earlier | -1.517 | -0.171 | -3.143 | +0.108 | -2.052 |
| 44 | distilled | -0.027 | -0.007 | -0.363 | +0.035 | -0.062 |
| 44 | earlier | -1.657 | -0.241 | +0.579 | +0.229 | -1.421 |
| Mean | distilled | -0.358 | -0.066 | -0.271 | -0.011 | +0.056 |
| Mean | earlier | -1.699 | -0.153 | -1.016 | +0.156 | -1.509 |

Per-seed paired 95% intervals and absolute payoffs are in [summary.json](summary.json). These fixed-opponent results do not measure exploitability.

The mean Single Deep CFR minus distilled difference against the earlier policy was +0.056 chips/hand, with mixed signs across seeds. Against that policy as a paired reference, Single Deep CFR's per-seed differences were -1.056, -2.052, -1.421 chips/hand. Removing final policy distillation did not fix the main performance gap at this CPU-scale budget. The earlier checkpoint remains the playable reference.
