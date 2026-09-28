# Kuhn sampled advantage probe

Tabular MCCFR chose the actions for every traversal. The neural models were fitted afterward from sampled records; this is an offline representation check, not end-to-end Deep CFR.

Both policies use **10,000 MCCFR iterations** and 62,080 sampled decision visits. Neural fitting took 3.86 additional seconds.

| Exact exploitability (lower is better) | Tabular average | Neural average |
| --- | ---: | ---: |
| Chips/hand | 0.006293 | 0.007502 |

Mean / maximum legal-action probability error: 0.000779 / 0.005336 across 12 evaluated information sets.
The policy fit used 12 information sets from its bounded reservoir; 0 tabular information sets were never reached.

| Advantage model | Held-out MSE | Zero-prediction MSE |
| --- | ---: | ---: |
| Seat 0 | 0.485162 | 0.760304 |
| Seat 1 | 0.459756 | 0.640938 |

Validation uses every tenth MCCFR iteration. Strategy samples are averaged per observed information set before fitting, and observed sets are weighted equally. This differs from the online average-policy training in the Deep CFR paper. The results are from one seed and do not establish neural self-play convergence.
