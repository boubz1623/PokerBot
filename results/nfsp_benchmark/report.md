# Kuhn NFSP benchmark

5 paired seeds; each policy was evaluated at a fixed 30,000-hand NFSP endpoint. All payoffs and best responses enumerate the full Kuhn tree, with equal seat weight. The DQN baseline has the same random-opponent pretraining and self-play budget. NFSP evaluation uses its average-policy network.

| Metric (chips/hand) | Initial DQN | DQN self-play final | NFSP final | NFSP better than DQN |
| --- | ---: | ---: | ---: | ---: |
| vs_random | +0.4583 ± 0.0000 | +0.1583 ± 0.0456 | +0.2359 ± 0.0432 | 4/5 |
| vs_equilibrium | -0.0694 ± 0.0000 | +0.0000 ± 0.0000 | -0.0561 ± 0.0218 | 0/5 |
| vs_cfr | -0.0604 ± 0.0003 | -0.0005 ± 0.0003 | -0.0542 ± 0.0179 | 0/5 |
| exploitability | +0.3833 ± 0.0456 | +0.2167 ± 0.0456 | +0.1485 ± 0.0199 | 4/5 |

Exploitability is lower-is-better; other payoffs are higher-is-better. A zero payoff against the equilibrium reference does not establish equilibrium. Five seeds show run-to-run variation, not generalization to larger poker games.

| Seed | DQN final exploitability | NFSP exploitability | DQN vs random | NFSP vs random |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.2500 | 0.1460 | +0.1250 | +0.2266 |
| 43 | 0.2500 | 0.1655 | +0.1250 | +0.2830 |
| 44 | 0.1667 | 0.1703 | +0.2083 | +0.2778 |
| 45 | 0.2500 | 0.1213 | +0.1250 | +0.1851 |
| 46 | 0.1667 | 0.1392 | +0.2083 | +0.2069 |
