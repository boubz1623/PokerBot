# Full-tree CFR vs external-sampling MCCFR

Both methods train for the same wall-clock budget on this machine. Timing covers policy updates only; initialization, exact best-response evaluation, and checkpoint I/O are excluded. Lower exploitability is better. MCCFR varies by sampled chance and opponent actions.

| Game | Method | Seed | Seconds | Iterations | Exploitability |
| --- | --- | ---: | ---: | ---: | ---: |
| kuhn | full_tree_cfr | — | 2.000 | 30903 | 0.001305 |
| kuhn | external_sampling_mccfr | 42 | 2.000 | 25369 | 0.006482 |
| kuhn | external_sampling_mccfr | 43 | 2.000 | 24432 | 0.007558 |
| kuhn | external_sampling_mccfr | 44 | 2.000 | 26156 | 0.002755 |
| leduc | full_tree_cfr | — | 5.006 | 359 | 0.075106 |
| leduc | external_sampling_mccfr | 42 | 5.000 | 3875 | 0.475677 |
| leduc | external_sampling_mccfr | 43 | 5.000 | 3835 | 0.472695 |
| leduc | external_sampling_mccfr | 44 | 5.000 | 3729 | 0.564228 |

| Game | MCCFR mean exploitability | MCCFR SD | Full-tree exploitability |
| --- | ---: | ---: | ---: |
| kuhn | 0.005599 | 0.002521 | 0.001305 |
| leduc | 0.504200 | 0.052007 | 0.075106 |
