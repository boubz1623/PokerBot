# Online Deep CFR versus tabular MCCFR

Each pair uses the same number of external-sampling traversals per player. Lower exact exploitability is better. Deep CFR uses iteration-weighted samples and extra neural fitting time; the tabular control uses vanilla MCCFR. The sampled average is the iteration-weighted empirical strategy memory before neural policy fitting. These are traversal-matched, not time-matched, results.

| Game | Seed | Traversals/player | Neural average | Sampled average | Tabular MCCFR | Strategy sample coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| leduc | 42 | 2000 | 0.563676 | 0.593937 | 0.739230 | 894/936 |
| leduc | 43 | 2000 | 0.755681 | 0.719864 | 0.781701 | 887/936 |
| leduc | 44 | 2000 | 0.660494 | 0.611402 | 0.805170 | 898/936 |

| Game | Neural mean ± SD | Sampled mean ± SD | Tabular mean ± SD |
| --- | ---: | ---: | ---: |
| leduc | 0.659950 ± 0.096003 | 0.641735 ± 0.068223 | 0.775367 ± 0.033423 |

The neural policy is learned from strategy samples while advantage networks select actions during the traversals. Per-seed JSON includes fitting time, memory counts, and loadable model paths.
