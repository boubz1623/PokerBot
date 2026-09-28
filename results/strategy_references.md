# Published Kuhn Poker strategy baseline

The most useful existing strategy data for this project is a **mixed-strategy
Nash equilibrium**. Kuhn is small enough that its optimal action probabilities
are known exactly.

Primary references:

- [Hoehn, Southey, Holte, and Bulitko, *Effective Short-Term Opponent Exploitation in Simplified Poker* (2005)](https://poker.cs.ualberta.ca/publications/AAAI05.pdf), especially its Kuhn Poker section. It gives the equilibrium parameterization and the game value.
- [Google DeepMind OpenSpiel's `GetOptimalPolicy` implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/kuhn_poker/kuhn_poker.cc), which publishes probabilities for all twelve information sets. OpenSpiel's game implementation specifies a one-chip ante, one-chip bet, and net-chip returns.

Both references describe the same two-player game as `src/env/kuhn_poker.py`:
one card each from J/Q/K, ante one, one possible bet of one, and net-chip rewards.
The paper's *pass* means `CHECK` before a bet and `FOLD` when facing one; its
second *bet* means `CALL` when facing a bet. OpenSpiel uses the same contextual
pass/bet convention. Our environment gives those actions separate names.

## One exact equilibrium to compare against

The paper describes a family of seat-0 strategies using a parameter `gamma`
from 0 to 1. We choose **gamma = 1/2**, so both weak-card bluffing and
strong-card betting are visible. The probabilities below are for the listed
action; the other legal action gets the remaining probability.

| Seat | Public history | Own card | Action | Probability |
| ---: | --- | --- | --- | ---: |
| 0 | start | J | Bet | 1/6 |
| 0 | start | Q | Bet | 0 |
| 0 | start | K | Bet | 1/2 |
| 0 | check-bet | J | Call | 0 |
| 0 | check-bet | Q | Call | 1/2 |
| 0 | check-bet | K | Call | 1 |
| 1 | check | J | Bet | 1/3 |
| 1 | check | Q | Bet | 0 |
| 1 | check | K | Bet | 1 |
| 1 | bet | J | Call | 0 |
| 1 | bet | Q | Call | 1/3 |
| 1 | bet | K | Call | 1 |

For general `gamma`, seat 0 bets first with J at `gamma/3`, with Q at 0,
and with K at `gamma`. After check-bet, seat 0 calls with Q at
`(1 + gamma)/3`; J always folds and K always calls. Seat 1's probabilities
remain as in the table for every member of this equilibrium family.

This reference is implemented in `src/agents/equilibrium_agent.py`, with exact
rational probabilities. The independent game-tree enumerator in
`src/evaluation/equilibrium_benchmark.py` reproduces the published game value:

| Reference measure | Net chips/hand |
| --- | ---: |
| Equilibrium seat 0 vs equilibrium seat 1 | -1/18 = -0.05556 |
| Equilibrium seat 1 vs equilibrium seat 0 | +1/18 = +0.05556 |
| Worst payoff against any pure opponent, reference in seat 0 | -1/18 |
| Worst payoff against any pure opponent, reference in seat 1 | +1/18 |

All 64 deterministic opponent policies per seat and all six ordered deals are
enumerated. A mixed opponent cannot improve on the best pure response, so this
checks the reference against every opponent strategy in Kuhn. Tests repeat the
value and best-response checks for `gamma` 0, 1/2, and 1.

## Our saved DQN checkpoints against the reference

These payoffs are exact, with no sampled hands. They measure the **DQN's** net
chips when its opponent follows the equilibrium policy.

| DQN checkpoint | DQN in seat 0 | DQN in seat 1 | Equal-seat mean |
| --- | ---: | ---: | ---: |
| Random-trained initial | -1/9 | -1/36 | -5/72 = -0.06944 |
| Selected self-play, +10,000 hands | -1/18 | +1/18 | 0 |
| Final self-play, +30,000 hands | -1/18 | +1/18 | 0 |

The selected and final DQNs obtain the game's value **against this equilibrium
opponent**. That does *not* make their own policies equilibria: their worst-case
equal-seat payoffs are -1/6 and -1/4 respectively, because another opponent
can adapt to their deterministic choices. Conversely, the initial model is
excellent against random play but fares worse against the reference.

The complete 12-state probability table and checkpoint numbers are in
[`equilibrium_benchmark.json`](self_play_seed43/equilibrium_benchmark.json).
Regenerate it with:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.equilibrium_benchmark
```

This benchmark is useful for evaluation and strategy analysis. Feeding the
reference actions directly as labels into the DQN would be imitation learning,
which answers a different question from whether reinforcement learning can
discover a robust strategy. The tabular CFR experiment provides a learned
mixed-policy comparison in [`cfr/strategy_comparison.md`](cfr/strategy_comparison.md).
