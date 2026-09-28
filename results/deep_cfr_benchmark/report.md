# Online Deep CFR versus tabular MCCFR

Each pair uses the same number of external-sampling traversals per player. Lower exact exploitability is better. Deep CFR uses iteration-weighted samples and extra neural fitting time; the tabular control uses vanilla MCCFR. The sampled average is the iteration-weighted empirical strategy memory before neural policy fitting. These are traversal-matched, not time-matched, results.

| Game | Seed | Traversals/player | Neural average | Sampled average | Tabular MCCFR | Strategy sample coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kuhn | 42 | 2000 | 0.073199 | 0.065456 | 0.021259 | 12/12 |
| kuhn | 43 | 2000 | 0.038209 | 0.038445 | 0.020711 | 12/12 |
| kuhn | 44 | 2000 | 0.050641 | 0.054807 | 0.018334 | 12/12 |
| leduc | 42 | 2000 | 1.514456 | 1.509596 | 0.739230 | 934/936 |
| leduc | 43 | 2000 | 1.888169 | 1.872055 | 0.781701 | 935/936 |
| leduc | 44 | 2000 | 1.683603 | 1.658792 | 0.805170 | 911/936 |

| Game | Neural mean ± SD | Sampled mean ± SD | Tabular mean ± SD |
| --- | ---: | ---: | ---: |
| kuhn | 0.054016 ± 0.017738 | 0.052902 ± 0.013606 | 0.020101 ± 0.001555 |
| leduc | 1.695410 ± 0.187136 | 1.680148 ± 0.182171 | 0.775367 ± 0.033423 |

The neural policy is learned from strategy samples while advantage networks select actions during the traversals. Per-seed JSON includes fitting time, memory counts, and loadable model paths.
