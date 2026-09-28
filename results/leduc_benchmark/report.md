# Leduc NFSP benchmark

Two-player six-card fixed-limit Leduc with two betting rounds and one raise per round. Each NFSP agent starts from random weights and trains for 30,000 hands. Evaluation enumerates all private/public deals and action branches; there is no hand sampling error. The uniform legal-action policy is the initial strategy reference, not an equilibrium benchmark.

Uniform exploitability: 2.3736 chips/hand; NFSP mean: 1.4161 ± 0.2314; improved in 5/5 seeds.

Uniform payoff vs random: +0.0000; NFSP mean: +1.2612 ± 0.1144 chips/hand.

CFR reference exploitability after 2,000 iterations: 0.0279; NFSP mean payoff against CFR: -0.5235 ± 0.0989 chips/hand.

| Seed | Vs random | Vs CFR | Exploitability |
| ---: | ---: | ---: | ---: |
| 42 | +1.1736 | -0.5319 | 1.5944 |
| 43 | +1.2993 | -0.4800 | 1.2439 |
| 44 | +1.1685 | -0.4652 | 1.2470 |
| 45 | +1.4430 | -0.6914 | 1.7330 |
| 46 | +1.2215 | -0.4487 | 1.2623 |

Lower exploitability is better. The tabular CFR policy is a learned reference, not an exact solved equilibrium. No checkpoint selection is applied to the fixed NFSP final results.
