# Leduc sampled advantage probe

Tabular MCCFR chose the actions for every traversal. The neural models were fitted afterward from sampled records; this is an offline representation check, not end-to-end Deep CFR.

Both policies use **20,000 MCCFR iterations** and 471,234 sampled decision visits. Neural fitting took 7.86 additional seconds.

| Exact exploitability (lower is better) | Tabular average | Neural average |
| --- | ---: | ---: |
| Chips/hand | 0.168850 | 0.179419 |

Mean / maximum legal-action probability error: 0.037754 / 0.666255 across 936 evaluated information sets.
The policy fit used 890 information sets from its bounded reservoir; 31 tabular information sets were never reached.

| Advantage model | Held-out MSE | Zero-prediction MSE |
| --- | ---: | ---: |
| Seat 0 | 9.499441 | 14.985633 |
| Seat 1 | 8.835732 | 12.103266 |

Validation uses every tenth MCCFR iteration. Strategy samples are averaged per observed information set before fitting, and observed sets are weighted equally. This differs from the online average-policy training in the Deep CFR paper. The results are from one seed and do not establish neural self-play convergence.
