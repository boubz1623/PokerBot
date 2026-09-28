# Kuhn Poker strategy report

Each row is one information set: own card, seat, and public history. Q-values are predicted net chips for legal actions, not probabilities. The greedy action has probability 1 under evaluation.

The best-response action is the move an opponent respecting private information would take **in this seat** against the checkpoint playing the other seat. It is a counterstrategy comparison, not a response to the action in the same row. An off-path response choice may be arbitrary among equally good choices.

Q-value scales can differ across checkpoints; compare action rankings within a row. Exact payoffs below come from game enumeration, not from the network's Q estimates.

## Exact payoff summary

| Checkpoint | Vs random, seat 0 | Vs random, seat 1 | Vs random, mean | Vs first, mean | Worst, seat 0 | Worst, seat 1 | Worst, mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial | +0.500 | +0.417 | +0.458 | +0.000 | -0.333 | -0.333 | -0.333 |
| selected | +0.167 | +0.250 | +0.208 | +0.333 | -0.167 | -0.167 | -0.167 |
| final | +0.000 | +0.250 | +0.125 | +0.083 | -0.333 | -0.167 | -0.250 |

## initial

Checkpoint: `checkpoints\dqn_seed42\agent_30000.pt`  
SHA-256: `0931914e1931ce263c88f6fe4b840100ceb1eb52e1e342bbb08e68d64dc3dc5a`

### Seat 0

| Card | Public history | Legal Q-values | Greedy | Best response in this seat | BR state reached? |
| --- | --- | --- | --- | --- | --- |
| Jack | start | check -0.950, bet -0.480 | bet | check | yes |
| Queen | start | check -0.016, bet +0.519 | bet | check | yes |
| King | start | check +1.512, bet +1.541 | bet | check | yes |
| Jack | check-bet | fold -0.987, call -1.854 | fold | fold | yes |
| Queen | check-bet | fold -0.990, call -0.059 | call | call | yes |
| King | check-bet | fold -1.014, call +2.010 | call | call | yes |

### Seat 1

| Card | Public history | Legal Q-values | Greedy | Best response in this seat | BR state reached? |
| --- | --- | --- | --- | --- | --- |
| Jack | check | check -1.053, bet -0.619 | bet | check | no |
| Queen | check | check -0.247, bet +0.551 | bet | check | no |
| King | check | check +0.964, bet +1.508 | bet | check | no |
| Jack | bet | fold -0.998, call -1.823 | fold | fold | yes |
| Queen | bet | fold -1.002, call -0.058 | call | call | yes |
| King | bet | fold -1.021, call +2.006 | call | call | yes |


## selected

Checkpoint: `checkpoints\self_play_seed43\agent_10000.pt`  
SHA-256: `7e75ebca5daef2da2672057fd9b98412a3a4a57946ab5c3960119bfdbfe74b70`

### Seat 0

| Card | Public history | Legal Q-values | Greedy | Best response in this seat | BR state reached? |
| --- | --- | --- | --- | --- | --- |
| Jack | start | check -0.994, bet -1.810 | check | check | yes |
| Queen | start | check -0.094, bet -0.414 | check | check | yes |
| King | start | check +1.652, bet +1.292 | check | bet | yes |
| Jack | check-bet | fold -1.001, call -1.978 | fold | fold | yes |
| Queen | check-bet | fold -1.001, call -0.108 | call | fold | yes |
| King | check-bet | fold -0.983, call +1.979 | call | fold | no |

### Seat 1

| Card | Public history | Legal Q-values | Greedy | Best response in this seat | BR state reached? |
| --- | --- | --- | --- | --- | --- |
| Jack | check | check -1.002, bet -1.512 | check | check | yes |
| Queen | check | check +0.110, bet -0.651 | check | check | yes |
| King | check | check +0.955, bet +1.403 | bet | bet | yes |
| Jack | bet | fold -1.000, call -1.976 | fold | fold | no |
| Queen | bet | fold -0.997, call -0.017 | call | fold | no |
| King | bet | fold -0.990, call +1.994 | call | fold | no |


## final

Checkpoint: `checkpoints\self_play_seed43\agent_30000.pt`  
SHA-256: `dc9b233c55cd8c15294e41a54472b3e39a616137f569745622e402f63f807890`

### Seat 0

| Card | Public history | Legal Q-values | Greedy | Best response in this seat | BR state reached? |
| --- | --- | --- | --- | --- | --- |
| Jack | start | check -1.003, bet -1.668 | check | check | yes |
| Queen | start | check -0.239, bet -0.311 | check | check | yes |
| King | start | check +1.007, bet +1.445 | bet | bet | yes |
| Jack | check-bet | fold -1.002, call -1.997 | fold | fold | yes |
| Queen | check-bet | fold -1.001, call -1.080 | fold | fold | yes |
| King | check-bet | fold -0.996, call +1.972 | call | fold | no |

### Seat 1

| Card | Public history | Legal Q-values | Greedy | Best response in this seat | BR state reached? |
| --- | --- | --- | --- | --- | --- |
| Jack | check | check -1.003, bet -1.792 | check | bet | yes |
| Queen | check | check +0.310, bet +0.249 | check | check | yes |
| King | check | check +0.925, bet +1.538 | bet | check | yes |
| Jack | bet | fold -1.002, call -1.987 | fold | fold | yes |
| Queen | bet | fold -1.001, call -0.795 | call | fold | yes |
| King | bet | fold -1.000, call +2.044 | call | fold | no |

## Changes in greedy actions

### initial → selected

- Seat 0, jack, start: bet → check
- Seat 0, queen, start: bet → check
- Seat 0, king, start: bet → check
- Seat 1, jack, check: bet → check
- Seat 1, queen, check: bet → check

### selected → final

- Seat 0, king, start: check → bet
- Seat 0, queen, check-bet: call → fold

## One-change experiments

For each row, start from the earlier checkpoint's greedy policy and apply only that action change. These exact payoff deltas show local effects; simultaneous changes can interact, so the deltas need not add up to the later checkpoint's result.

| Comparison | Seat | Card | History | Change | Δ vs random | Δ worst case |
| --- | ---: | --- | --- | --- | ---: | ---: |
| initial → selected | 0 | jack | start | bet → check | -0.083 | +0.083 |
| initial → selected | 0 | queen | start | bet → check | -0.083 | +0.000 |
| initial → selected | 0 | king | start | bet → check | +0.000 | -0.083 |
| initial → selected | 1 | jack | check | bet → check | -0.042 | +0.083 |
| initial → selected | 1 | queen | check | bet → check | -0.042 | +0.083 |
| selected → final | 0 | king | start | check → bet | +0.000 | +0.000 |
| selected → final | 0 | queen | check-bet | call → fold | -0.083 | +0.000 |
