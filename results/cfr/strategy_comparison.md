# CFR strategy after training

The listed action is BET before a wager or CALL when facing one. The other legal action receives the remaining probability. The reference is the published Kuhn equilibrium with gamma = 1/2; the DQN column is its deterministic greedy choice.

| Seat | Card | History | Listed action | Published P | CFR P | DQN choice |
| ---: | --- | --- | --- | ---: | ---: | --- |
| 0 | Jack | start | bet | 0.167 | 0.203 | check |
| 0 | Queen | start | bet | 0.000 | 0.000 | check |
| 0 | King | start | bet | 0.500 | 0.625 | check |
| 0 | Jack | check-bet | call | 0.000 | 0.000 | fold |
| 0 | Queen | check-bet | call | 0.500 | 0.539 | call |
| 0 | King | check-bet | call | 1.000 | 1.000 | call |
| 1 | Jack | check | bet | 0.333 | 0.331 | check |
| 1 | Queen | check | bet | 0.000 | 0.000 | check |
| 1 | King | check | bet | 1.000 | 1.000 | bet |
| 1 | Jack | bet | call | 0.000 | 0.000 | fold |
| 1 | Queen | bet | call | 0.333 | 0.338 | call |
| 1 | King | bet | call | 1.000 | 1.000 | call |

Source: [Hoehn et al. (2005)](https://poker.cs.ualberta.ca/publications/AAAI05.pdf) and [OpenSpiel's optimal Kuhn policy](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/kuhn_poker/kuhn_poker.cc).
