# Poker RL — Kuhn Poker, PyTorch DQN, and tabular CFR

An educational Python project progressing toward PyTorch reinforcement learning.
Milestone 1 contains a tested game environment, a random agent, and a reproducible
simulation. Milestone 2 adds a small PyTorch DQN trained against the random agent,
with replay, a target network, checkpoints, and separate evaluation.
Later experiments add frozen-opponent self-play, exact strategy analysis,
tabular CFR, Neural Fictitious Self-Play (NFSP), and fixed-limit Leduc poker.

## Run

The recorded environment uses Python 3.13.2 on Windows. Milestone 1 alone works
with Python 3.10+ and the standard library. For the full project, use a Python
version supported by PyTorch (Python 3.13 is tested here). From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.evaluation.random_vs_random --games 100000 --seed 42 --output results/random_vs_random_seed42.json
.\.venv\Scripts\python.exe -m src.training.train_dqn --episodes 30000 --seed 42
.\.venv\Scripts\python.exe -m src.evaluation.evaluate checkpoints/dqn_seed42/agent_30000.pt --games-per-seat 50000 --output results/dqn_seed42/final_evaluation.json
.\.venv\Scripts\python.exe -m src.training.train_self_play --episodes 30000 --seed 43
.\.venv\Scripts\python.exe -m src.evaluation.strategy_report
.\.venv\Scripts\python.exe -m src.evaluation.equilibrium_benchmark
.\.venv\Scripts\python.exe -m src.training.train_cfr --iterations 20000 --eval-every 2000
.\.venv\Scripts\python.exe -m src.evaluation.multi_seed_benchmark
.\.venv\Scripts\python.exe -m src.training.distill_cfr --steps 2000
.\.venv\Scripts\python.exe -m src.evaluation.nfsp_benchmark
.\.venv\Scripts\python.exe -m src.training.train_leduc_cfr --iterations 2000 --eval-every 500
.\.venv\Scripts\python.exe -m src.evaluation.leduc_benchmark
```

Run Python normally (without `-O`) to keep the simulation's invariant assertions
enabled. Environment input validation also runs independently of these assertions.

## Rules

Two players each ante one chip. A three-card deck contains Jack, Queen, King,
ordered weakest to strongest. Each player receives one private card without
replacement; the unused card stays hidden. Player 0 acts first every hand.

- With no outstanding bet, a player can check or bet one chip.
- After the first player checks, the second can check or bet.
- Facing a bet, a player can fold or call one chip. There are no raises.
- Two checks end in a showdown. A call also ends in a showdown.
- At showdown, the higher card wins. Distinct cards mean no ties.
- A fold immediately awards the pot to the other player.

Rewards measure **net chips**, subtracting each player's ante and any bet/call.
Check-check pays the winner +1 and loser -1. Bet-call pays +2/-2.
After a fold, the winner nets +1 and loser -1, even though the pot contains
three chips: the bettor also recovers their own two-chip investment.

## State and actions

The environment keeps the two cards internally. Agents receive an immutable
`Observation` containing only:

| Field | Representation |
| --- | --- |
| `player` | Seat 0 or 1 |
| `card` | Own card: `JACK=0`, `QUEEN=1`, `KING=2` |
| `history` | Tuple of public `Action` values in chronological order |
| `contributions` | Two chip totals, including antes, indexed by seat |
| `pot` | Sum of contributions |
| `legal_actions` | Tuple of available actions; empty when not this seat's turn |
| `terminal` | Whether the hand has ended |

Actions are `CHECK=0`, `BET=1`, `FOLD=2`, `CALL=3`. Pass `Action` members to
`step`, not raw integers. Keeping all four actions explicit makes the betting
rules easy to inspect. The neural network uses these stable indices and masks
illegal actions. The numerical encoding is described below.

| Public decision history | Acting seat | Legal actions |
| --- | --- | --- |
| Empty | 0 | Check, bet |
| Check | 1 | Check, bet |
| Bet | 1 | Fold, call |
| Check, bet | 0 | Fold, call |

The five terminal histories are check-check, bet-fold, bet-call,
check-bet-fold, and check-bet-call. Every hand lasts two or three actions.
The private card plus seat and public history describe what a player knows,
often called an **information set**. The opponent's card must not be given to
an agent. Python's private attribute convention is an API boundary, not a
security sandbox; agents deliberately receive observations only.

## Environment API

```python
from src.env.kuhn_poker import KuhnPoker
from src.agents.random_agent import RandomAgent

env = KuhnPoker(seed=42)
agents = [RandomAgent(seed=43), RandomAgent(seed=44)]
env.reset()
while not env.terminal:
    seat = env.current_player
    action = agents[seat].act(env.observe(seat))
    rewards = env.step(action)
print(rewards)  # Net rewards for seats 0 and 1
```

`reset()` returns player 0's observation. `step()` returns `(0, 0)` before
termination and the final reward tuple on termination. `observe(seat)` obtains
a fresh observation. Stepping before reset or after termination raises an error;
illegal actions are rejected without changing the hand.

`reset(cards=(Card.JACK, Card.KING))` supports deterministic testing. Normal
simulation always uses random dealing. Each environment and agent has its own
local random generator. Repeated resets advance the environment RNG; explicitly
passing `reset(seed=...)` restarts it. Reproducibility is intended within the same
Python runtime; random sampling details can differ between Python versions.

## Verification and recorded experiment

Six environment tests cover all **30 deal/terminal-path
combinations**, legal action sets, invalid actions, payoff accounting, reset,
private observations, all six possible deals, and seeded reproducibility.

The recorded 100,000-hand run with seed 42 produced:

| Metric | Result |
| --- | --- |
| Seat 0 average net chips/hand | +0.12651 |
| Seat 1 average net chips/hand | -0.12651 |
| Approximate 95% interval for seat 0's mean | [0.11751, 0.13551] |
| Wins: seat 0 / seat 1 | 56,275 / 43,725 |
| Zero-sum hands | 100,000 / 100,000 |
| Mean / maximum action count | 2.24923 / 3 |

All selected actions were legal and every hand terminated. The JSON report also
contains action counts per seat and counts for every terminal history. Divide
an action count by the sum for that seat to obtain its overall action frequency;
conditional frequencies should instead use only the relevant decision context.

Uniform random play has an exact expected payoff of **+0.125 chips for seat 0**,
not zero. Each action has probability 1/2. Bet-fold occurs with probability 1/4
and earns seat 0 +1; check-bet-fold occurs with probability 1/8 and costs seat 0
1. All showdown paths average zero over the six equally likely deals. Thus
1/4 - 1/8 = 1/8. The exhaustive test independently weights every terminal
payoff by its path probability and verifies this expectation. The recorded
estimate is consistent with it; the expected mean action count is 2.25.

The confidence interval describes sampling uncertainty, not proof of correctness.
Deterministic tests check rules; many simulated hands check integration and
statistics. Seat advantage also means future agent comparisons should swap
seats and report chip payoffs, rather than relying only on win counts.

## Files

```text
src/
  env/kuhn_poker.py                 Rules, observation, transition, payoffs
  env/leduc_poker.py                Two-round fixed-limit Leduc game
  agents/random_agent.py           Uniform legal-action policy
  agents/equilibrium_agent.py      Published mixed Kuhn equilibrium
  agents/cfr_agent.py              Saved tabular mixed CFR policy
  agents/leduc_cfr_agent.py        Saved tabular Leduc CFR policy
  agents/dqn_agent.py              PyTorch network, learning, checkpoints
  agents/neural_policy.py          Legal-action stochastic neural policy
  agents/advantage_network.py      Sampled-regret PyTorch regressor
  rl/encoding.py                  Nine-input information-set encoding
  rl/leduc_encoding.py            Leduc private/public-history encoding
  rl/replay_buffer.py             Replay memory and transition records
  rl/reservoir_buffer.py          Uniform history of best-response decisions
  rl/traversal_buffer.py          Bounded MCCFR sample reservoirs
  training/transitions.py         Learner-turn transition construction
  training/train_dqn.py           Training, checkpoint metrics, plots
  training/train_self_play.py     Frozen-opponent pool and self-play training
  training/train_cfr.py           Full-tree CFR, evaluation, and plot
  training/train_leduc_cfr.py     Full-tree Leduc CFR reference
  training/train_mccfr.py         External-sampling CFR and sample collection
  training/train_advantage_probe.py Offline neural sample check
  training/train_deep_cfr.py      Online sampled neural CFR
  training/distill_cfr.py         Neural imitation wiring check
  training/train_nfsp.py          Neural fictitious self-play in Kuhn/Leduc
  evaluation/evaluate.py          Sampled and exact evaluation vs random
  evaluation/kuhn_exact.py        Exact matches and best responses
  evaluation/strategy_report.py   Full information-set comparison
  evaluation/equilibrium_benchmark.py Exact mixed-policy benchmark
  evaluation/multi_seed_benchmark.py Five-seed DQN comparison
  evaluation/nfsp_benchmark.py    Paired five-seed Kuhn NFSP comparison
  evaluation/leduc_exact.py       Full-tree Leduc payoffs and best response
  evaluation/leduc_benchmark.py   Five-seed Leduc NFSP comparison
  evaluation/mccfr_benchmark.py   Equal-update-time CFR comparison
  evaluation/mccfr_learning_curve.py Longer Leduc MCCFR run
  evaluation/deep_cfr_benchmark.py Paired online neural/tabular comparison
  evaluation/random_vs_random.py   Simulation and JSON statistics
tests/test_kuhn_environment.py     Environment and integration tests
tests/test_dqn.py                  RL correctness and integration tests
tests/test_self_play.py            Self-play, tournament, and best-response tests
tests/test_strategy_report.py      Strategy-report and reachability checks
tests/test_equilibrium_benchmark.py Published value and policy checks
tests/test_cfr.py                  CFR convergence and checkpoint checks
tests/test_multi_seed_benchmark.py Repeated-run and aggregation checks
tests/test_neural_policy.py        Mixed policy, reservoir, and NFSP checks
tests/test_leduc.py                Leduc rules, hidden cards, and tree size
tests/test_leduc_cfr.py            Leduc CFR information-set and learning checks
tests/test_mccfr.py                Sampled CFR and policy compatibility tests
tests/test_advantage_probe.py      Sample collection and neural probe tests
tests/test_deep_cfr.py             Online traversal and benchmark checks
results/                          Recorded simulation output
checkpoints/                      PyTorch checkpoints (ignored by Git)
notebooks/                        Reserved for future analysis
requirements.txt                  PyTorch, NumPy, Matplotlib
```

## Learning concepts and next steps

A hand is an **episode**. An **action** changes the game state. A player's
observation reveals only part of that state, which makes poker an
**imperfect-information game**. A **policy** maps observations to actions or
action probabilities; the random policy assigns equal probability to each legal
action. The terminal net payoff is the **reward**.

## Milestone 2: how the DQN learns

Read `encoding.py`, `transitions.py`, `dqn_agent.py`, then `train_dqn.py` in that
order to follow the data through the learner.

The state vector has **nine float32 inputs**: three one-hot entries for the
private card, two for the seat, and four for the public decision history.
There are twelve actual decision information sets. Pot and contributions are
already determined by history, so the encoding does not duplicate them.
Opponent cards are never encoded. Terminal transitions use a zero placeholder
vector and no legal actions; the target calculation never evaluates that vector.

The network is `9 → 32 → 32 → 4`, with ReLU hidden layers. Its four outputs are
**Q-values**, estimates of expected final net chips when choosing an action and
then following a greedy continuation against the training opponent. They are
not action probabilities. Only legal outputs participate in action selection
and in the Bellman target.

**Epsilon-greedy exploration** chooses a uniform legal action with probability
epsilon; otherwise it chooses the highest legal Q-value. Epsilon falls linearly
from 1.0 to 0.05 over the first 80% of training. Ties select the first action
index. Evaluation always uses epsilon zero and does not advance the learner's
exploration RNG.

The learner alternates seats each hand. When it is seat 1, the opponent acts
first. Each replay transition begins at a learner decision, includes the
opponent's response, and ends at the next learner decision or the end of the
hand. For example, learner check → opponent bet gives a nonterminal transition
back to the learner's fold/call choice. Learner bet → opponent fold gives a
terminal reward of +1. Every reward is from the learner's seat's perspective.
This avoids accidentally maximizing the opponent's Q-values.

The **replay buffer** retains the latest 10,000 transitions and samples batches
of 64 without replacement after 256 transitions of warmup. One optimizer update
runs per subsequent learner decision. Reusing randomly sampled experience
reduces correlations between consecutive updates.

For a nonterminal transition the **Bellman target** is:

```text
target = reward + gamma * max(target_network(next_state)[legal_next_actions])
```

For a terminal transition it is simply the final reward. `gamma=1.0` keeps
the full chip payoff in these short finite hands. Training uses mean squared
error between the chosen action's online Q-value and its target, Adam with
learning rate 0.001, and gradient norm clipping at 10. The **target network**
is frozen between hard copies from the online network every 200 optimizer
updates, making the training targets less sensitive to each individual update.

The default run creates checkpoints at 0, 5,000, …, 30,000 hands and writes:

- `results/dqn_seed42/metrics.json`: settings, library versions, interval training
  rewards/losses, epsilon, and evaluation reports.
- `results/dqn_seed42/learning_curves.png`: training rewards, evaluation with
  approximate confidence intervals, exact evaluation, and epsilon.
- `checkpoints/dqn_seed42/agent_30000.pt`: the final model, with earlier snapshots
  in the same directory.

Use a different `--seed`, `--output`, or `--checkpoint-dir` for another experiment.
Reusing the same directories overwrites matching artifacts. Checkpoints contain
network, target-network, optimizer, architecture/encoding version, episode, and
update count. `DQNAgent.load(path)` restores them for inference or further manual
updates. **Exact training resumption is not implemented**: replay contents and
random-generator states are not saved, and the training CLI starts a fresh run.

Evaluation uses fresh games and separate random generators, equally weights
the two seats, and reports seat-specific rewards, approximate 95% confidence
intervals, wins/losses, and action frequencies. The combined random-vs-random
baseline is zero. Training reward includes exploration and should not be treated
as the greedy policy's strength. Checkpoint evaluations are repeated comparisons,
not a simultaneous statistical guarantee. The standalone final evaluation uses
a separate seed and reloads the saved model.

`exact_vs_random` enumerates the six deals and every possible random-opponent
response, giving the greedy policy's exact expected reward without Monte Carlo
noise. This is an opponent-specific performance measure, **not exploitability**.
A greedy DQN learns a deterministic policy against this fixed opponent; beating
random play does not demonstrate equilibrium play or a robust mixed strategy.

The RL tests check information-set encoding, learner/opponent transitions,
reward perspective, illegal-action masking, terminal Bellman targets, replay
behavior, optimizer updates, target synchronization, checkpoint round trips,
known-policy exact evaluation, and reproducible short training runs.

### Recorded Milestone 2 experiment

All **15 tests passed**. The seed-42 run trained for 30,000 hands and saved seven
checkpoints. Exact seat-balanced performance against random rose from -0.16667
before training to +0.45833 chips/hand at the final checkpoint.

Reloading that checkpoint and playing 100,000 fresh evaluation hands with seed
54321 produced:

| Metric | Result |
| --- | --- |
| Seat 0 mean / exact expected payoff | +0.51144 / +0.50000 |
| Seat 1 mean / exact expected payoff | +0.42212 / +0.41667 |
| Combined mean / exact expected payoff | +0.46678 / +0.45833 |
| Combined approximate 95% interval | [0.45717, 0.47639] |
| Seat-balanced random baseline | 0.00000 |

See [the learning curves](results/dqn_seed42/learning_curves.png) and
[the final evaluation report](results/dqn_seed42/final_evaluation.json).
This is one training seed, not a claim about robustness across training seeds.
The learned policy always bets when acting first; random opponents fold often
enough to reward that behavior. This is a useful illustration of why exploiting
one weak opponent and learning a broadly strong poker strategy are different goals.

Next come broader fixed-opponent evaluation and multiple training seeds. Leduc
and a human-vs-AI interface remain later stages. All neural
training and inference use PyTorch. This project is for local simulation and
learning, not public poker-platform automation.

## Milestone 3: incremental self-play

`python -m src.training.train_self_play` starts the learner from the saved
Milestone 2 checkpoint. The first 5,000 hands use that checkpoint as a **frozen
opponent**. After each interval, a snapshot of the learner joins a pool; for
subsequent hands, the opponent is sampled uniformly from frozen pool members,
with a 20% chance of a random agent. The learner still alternates seats every
hand. Its replay buffer is fresh, and its exploration rate falls from 0.30 to
0.05 over 80% of the additional hands. Opponent snapshots never receive
gradient updates. This keeps each opponent policy fixed while the learner
adapts to a growing set of past policies.

The run saves `checkpoints/self_play_seed43/agent_<additional_hands>.pt` and
records these exact, seat-balanced metrics in `results/self_play_seed43`:

- **Vs random:** expected chips against uniform random actions, averaged over
  every deal and opponent response.
- **Vs initial:** expected chips against the 30,000-hand Milestone 2 checkpoint,
  playing both seats.
- **Worst case:** expected chips when the other player chooses a best response
  to the learner's current greedy strategy. This exposes exploitable habits;
  higher (less negative) is better.
- **Tournament:** a payoff matrix between all self-play checkpoints, including
  the starting checkpoint, with each pair playing both seats. Entries are
  expected chips for the row agent; the matrix is antisymmetric.

Kuhn has only six information sets per seat and two legal actions at each. The
best-response evaluator enumerates all 64 pure opponent policies and all six
deals. Each opponent policy chooses once for every private card and public
history, so it cannot see the learner's card. This exact measure has no sampling
error for a deterministic greedy policy. It is a worst-case payoff, not a
probability of winning. A deterministic DQN may remain exploitable; comparison
with a mixed-strategy method such as CFR is included below.

`results/self_play_seed43/metrics.json` also records training reward, loss,
epsilon, opponent counts, pool size, and library versions. The tournament has
its own `tournament.json`, and `self_play_curves.png` plots the three evaluation
measures. The self-play CLI accepts `--initial-checkpoint`, `--snapshot-every`,
`--random-fraction`, `--episodes`, `--seed`, `--output`, and `--checkpoint-dir`.
Use a new output/checkpoint directory for another run. As with Milestone 2,
checkpoints support inference and optimizer restoration, but the CLI does not
resume replay, opponent-selection RNG, or environment RNG state.

The report selects one trained checkpoint by highest seat-balanced worst-case
payoff, breaking ties by payoff against random, then against the starting
checkpoint, then by earlier training step. This is a transparent selection rule
for this experiment, not a proof of overall poker strength.

### Recorded self-play experiment

The seed-43 run trained for 30,000 additional hands.
All numbers below are exact expected net chips per hand, with equal seat weight.

| Additional hands | Vs random | Vs initial | Worst case |
| ---: | ---: | ---: | ---: |
| 0 | +0.45833 | 0.00000 | -0.33333 |
| 5,000 | +0.16667 | +0.33333 | -0.16667 |
| 10,000 | +0.20833 | +0.33333 | -0.16667 |
| 15,000–25,000 | +0.20833 | +0.25000 | -0.16667 |
| 30,000 | +0.12500 | +0.08333 | -0.25000 |

The selection rule chooses
`checkpoints/self_play_seed43/agent_10000.pt`.
That checkpoint is less vulnerable to a best response than the initial model
and beats the initial model directly. It also gives up some profit against
random play. The final checkpoint regressed on the worst-case measure, which is
why the final training step should not automatically be treated as the best.
The final checkpoint did score highest in the tournament average against the
saved checkpoints; these metrics answer different questions. This is one seed
and one pool schedule, so run more seeds before drawing general conclusions.

## Strategy inspection

Run `python -m src.evaluation.strategy_report` to regenerate
`results/self_play_seed43/strategy_report.md` and a machine-readable JSON copy.
The report compares the initial random-trained, selected 10,000-hand, and final
30,000-hand checkpoints across **all 12 information sets**. Each row lists
legal-action Q-values, the greedy choice, and what an exact best responder
would choose in that seat against the checkpoint playing the opposite seat.
Off-path best-response choices are marked; they may be arbitrary among equally
good actions. The report also records checkpoint hashes and exact seat-specific
payoffs so the interpretation is tied to the saved models. Q-values are
network estimates; compare actions within a row rather than comparing their
raw magnitudes across checkpoints.

The random-trained agent bets first with J, Q, and K. That extracts chips from
a random opponent but permits a counterstrategy. The selected self-play model
checks all three cards when acting first; after a check by seat 0, its seat-1
policy checks J and Q and bets K. It still folds J and calls with Q or K when
facing a bet. It has no first-action bluff in its greedy strategy.

The final model changes only two of the 12 greedy decisions relative to the
selected model: it bets K first and folds Q after check–bet. One-change
experiments in the report apply each change separately to the selected policy.
Neither isolated change worsens the worst-case payoff, but their combination
lowers it from -0.16667 to -0.25000 chips/hand. This illustrates that strategy
changes interact. The Q fold alone lowers payoff against random by 0.08333.
These exact results describe the deterministic greedy policies, not the
exploratory behavior used during training.

## Published strategy reference

The [strategy reference notes](results/strategy_references.md) map the
University of Alberta and OpenSpiel Kuhn equilibrium probabilities onto our
actions. The chosen mixed policy has exact game value **-1/18 chip per hand for
seat 0** and **+1/18 for seat 1**. Our enumerator verifies those values and
checks every pure opponent response. The
[benchmark data](results/self_play_seed43/equilibrium_benchmark.json) compares
the three saved DQNs against that policy. This gives us a source-grounded
reference for bluffing and value betting.

## Tabular CFR comparison

`python -m src.training.train_cfr` runs full-tree Counterfactual Regret
Minimization. Each iteration visits all six ordered deals and all terminal
paths. For each private-card/public-history information set, it compares the
expected payoff of each legal action with the payoff of the current mixture.
The difference, weighted by the opponent's reach probability, updates the
action's **counterfactual regret**. Regret matching puts probability on actions
with positive cumulative regret; with none, it plays both actions equally.
The reported policy is an **average strategy**, weighted by the acting
player's reach probability over training. Regrets for both players are
computed from the same frozen policy and applied together after each complete
tree traversal.

This is deliberately tabular: Kuhn has only 12 information sets. It has no
neural network to train; PyTorch remains the framework for all DQN network
training, checkpoints, and inference. CFR learns its mixed policy from the
game tree rather than copying the published strategy.

The default run saves JSON policy snapshots under `checkpoints/cfr/` and writes
[`metrics.json`](results/cfr/metrics.json),
[`exploitability.png`](results/cfr/exploitability.png), and a
[`strategy_comparison.md`](results/cfr/strategy_comparison.md) covering all 12
states against the published equilibrium and selected DQN. Checkpoints are
inference policies; the regret and average-strategy accumulators needed to
resume training are not serialized.

After 20,000 iterations, the average CFR policy gives seat 0 **-0.05554**
chips/hand against itself, near the published **-1/18 = -0.05556**. Its
seat-balanced exploitability is **0.00163 chips/hand**, down from 0.45833 for
the initial uniform policy. Exploitability is calculated from exact best
responses in each seat: zero is the equilibrium target and smaller is better.
For comparison, the selected DQN's corresponding value is 0.16667. The CFR
policy earns +0.14545 against random and +0.00142 against the selected DQN,
both with equal seat weights. These are exact game-tree expectations, not
sampled match results. The DQN remains more profitable against random, while
CFR is much less vulnerable to an adapting opponent.

## Five-seed DQN benchmark

`python -m src.evaluation.multi_seed_benchmark` compares seeds 42–46. Each
agent trains for 30,000 hands against random play, then 30,000 hands with the
frozen-opponent self-play pool. The benchmark reuses the matching seed-42 run,
selects one self-play snapshot using the training selection rule, and also
evaluates every fixed 30,000-hand final checkpoint. All comparisons enumerate
the complete Kuhn game tree and give equal weight to both seats.

| Mean chips per hand | Initial DQN | Selected self-play | Fixed final |
| --- | ---: | ---: | ---: |
| Vs random | +0.4583 | +0.2417 | +0.1583 |
| Vs published equilibrium | -0.0694 | -0.0278 | +0.0000 |
| Vs learned CFR | -0.0604 | -0.0275 | -0.0005 |
| Exploitability (lower is better) | 0.3833 | 0.1667 | 0.2167 |

The fixed final checkpoints reduce exploitability in all five seeds, though
they surrender some payoff against random play in all five. Selected snapshots
achieve lower exploitability on average, but their selection uses this metric,
so that difference is partly an in-sample result. A zero seat-balanced payoff
against the equilibrium reference does **not** mean the DQN is at equilibrium:
the final policies can still lose an average 0.2167 chips per hand to an exact
best response. This pattern supports self-play as a useful training stage, but
the remaining gap to CFR (0.00163 exploitability) is substantial.

The [full report](results/multi_seed/report.md),
[per-seed CSV](results/multi_seed/per_seed.csv),
[machine-readable results](results/multi_seed/summary.json), and
[comparison plot](results/multi_seed/comparison.png) contain the per-seat
results and checkpoint paths. The next experiment should aim to learn a mixed
strategy, since deterministic greedy DQN actions cannot express the equilibrium
bluff and call frequencies in Kuhn poker.

## Neural mixed strategies and NFSP

`python -m src.training.distill_cfr` is a supervised representation check:
the neural policy fits the 12 saved CFR distributions, with a maximum action
probability error of **0.00041** after 2,000 steps. Its exploitability is
**0.00157**, close to CFR's **0.00163**. This confirms that the network can
represent a mixed Kuhn strategy; the imitation run is not reinforcement learning.

`python -m src.training.train_nfsp` trains a separate DQN best response and
neural average policy. Each seat samples best-response or average-policy mode
for an entire hand. A replay buffer trains the DQN; a uniform reservoir of
best-response decisions trains the average policy. Evaluation samples neither
actions nor hands: it enumerates the full Kuhn tree for the saved average
policy. This follows the [NFSP paper](https://arxiv.org/abs/1603.01121) and
its [fictitious self-play foundation](https://proceedings.mlr.press/v37/heinrich15.html).

The paired five-seed run starts each NFSP learner from the corresponding
30,000-hand random-opponent DQN, then uses 30,000 additional NFSP hands. At the
fixed final checkpoint, mean exploitability is **0.1485 ± 0.0199**, versus
**0.2167 ± 0.0456** for DQN self-play; NFSP improves in **4/5** seeds. NFSP
earns **+0.2359** chips/hand against random, versus **+0.1583** for DQN
self-play. It earns **-0.0542** against CFR, worse than DQN self-play's
**-0.0005**. Thus the robustness gain does not mean NFSP has surpassed the
DQN on every fixed opponent. See the [NFSP report](results/nfsp_benchmark/report.md),
[per-seed data](results/nfsp_benchmark/summary.json), and
[plot](results/nfsp_benchmark/comparison.png).

## Leduc poker

The [Leduc environment](src/env/leduc_poker.py) has a six-card deck, one
private card per player, a shared public card revealed after the first betting
round, two-chip bets in round one, four-chip bets in round two, and at most one
raise per round. These rules match the [University of Alberta description](https://poker.cs.ualberta.ca/publications/schauenberg.msc.pdf).
The environment hides the opponent's card and the future public card. Its
tests check all **5,520** distinct game-tree leaves, payoffs, and legal actions.
Separate Leduc encoding and five-action network heads let the same NFSP
training loop run on either game. Leduc evaluation enumerates all ordered
deals and action branches; its best response chooses one action per private
card, public card, and public-history information set.

The [Leduc CFR learner](src/training/train_leduc_cfr.py) uses simultaneous
full-tree regret updates and a reach-weighted average strategy over **936
information sets**. After 2,000 iterations, its exact exploitability is
**0.02785 chips/hand**. It provides a learned reference, not a proof of the
precise equilibrium.

Five Leduc NFSP seeds trained from random weights for 30,000 hands. Their mean
exploitability was **1.4161 ± 0.2314 chips/hand**, versus **2.3736** for a
uniform legal-action policy, improving in **5/5** seeds. They earned
**+1.2612 ± 0.1144** against uniform play but **-0.5235 ± 0.0989** against
CFR. NFSP clearly learns to exploit random play; its large gap to CFR shows
that it has not learned a robust Leduc strategy yet. See the
[Leduc report](results/leduc_benchmark/report.md),
[per-seed data](results/leduc_benchmark/summary.json), and
[plot](results/leduc_benchmark/comparison.png).

The implementation follows the original
[CFR paper](https://martin.zinkevich.org/publications/regretpoker.pdf) and is
cross-checked against [OpenSpiel's CFR algorithm](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/cfr.py).

## External-sampling MCCFR

`python -m src.training.train_mccfr --game kuhn` trains a seeded tabular
external-sampling MCCFR policy. Use `--game leduc` for Leduc and adjust
`--iterations`, `--eval-every`, and `--seed` as needed. Each iteration samples
one chance deal for each player. It expands all actions for the player whose
regrets are being updated and samples the other player's actions from the
current policy. Both traversals use a frozen policy; sampled opponent nodes
contribute to the simple-sampling average strategy. Unvisited information
sets stay uniform. The saved JSON policies use the existing `CFRAgent` and
`LeducCFRAgent` formats and work with the exact best-response evaluators.
Leduc's 936 legal information sets are enumerated once at initialization to
make those checkpoints complete; larger games would need lazy information-set
storage or abstraction. These are inference checkpoints, not resumable
training state. This follows
[OpenSpiel's external-sampling MCCFR implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/external_sampling_mccfr.py).

`python -m src.evaluation.mccfr_benchmark` trains full-tree CFR and three
MCCFR seeds for equal wall-clock **update time**: two seconds in Kuhn and five
seconds in Leduc by default. Setup, exact evaluation, and JSON output are
outside the clock. The recorded [report](results/mccfr_benchmark/report.md)
and [JSON](results/mccfr_benchmark/summary.json) contain iterations, exact
exploitability, and policy paths. Timing is machine-dependent, so rerun the
command to compare methods on another computer.

In the recorded three-seed comparison, MCCFR averaged **0.00560** Kuhn
exploitability versus **0.00130** for full-tree CFR at two seconds, and
**0.50420** Leduc exploitability versus **0.07511** at five seconds. Lower is
better. MCCFR completed roughly ten times as many Leduc iterations, but its
sample variance outweighed that advantage at this budget. These small games
still favor exhaustive CFR for a strong reference policy; MCCFR supplies the
sampled-regret foundation for later work on larger games.

### Longer Leduc run and neural sample probe

`python -m src.evaluation.mccfr_learning_curve` runs three seeded Leduc MCCFR
trajectories to 20,000 iterations, saving exact exploitability, update time,
decision visits, policy checkpoints, and a [plot](results/leduc_mccfr_curve/exploitability.png).
The [curve report](results/leduc_mccfr_curve/report.md) shows the mean dropping
from **2.37361** at initialization to **0.16934 ± 0.00247** at 20,000 iterations.
This confirms continued sampled learning, though the full-tree reference is
still stronger for this game.

`ExternalSamplingMCCFR.step(on_sample=...)` can now emit two kinds of training
examples without changing the seeded traversal: a traverser's action-aligned
instantaneous advantages, and the opponent's sampled current strategy. Each
example contains only the acting player's observation encoding, legal-action
mask, visible information-set key, iteration, and targets. Bounded reservoir
buffers hold these examples for PyTorch training.

`python -m src.training.train_advantage_probe --game kuhn` trains two advantage
regressors and one average-policy network from these records. `--game leduc`
uses the same pipeline. Every tenth traversal iteration is reserved for
validation. The strategy probe first averages reservoir records per
information set and fits each observed set equally; this makes it a clear
representation check, **not a full Deep CFR implementation**. Tabular MCCFR
still chooses all traversal actions. Exact exploitability compares the tabular
and neural average policies after the same number of traversals; neural fitting
time is reported separately. The result JSON and loadable `.pt` checkpoints
are saved under `results/<game>_advantage_probe_seed<seed>/` and
`checkpoints/<game>_advantage_probe_seed<seed>/`.

In the recorded seed-42 probes, after **10,000 Kuhn iterations** the tabular
and neural average policies have exact exploitability **0.00629** and
**0.00750**. After **20,000 Leduc iterations** they have **0.16885** and
**0.17942**. Both seat-specific advantage regressors beat a zero predictor
on held-out sampled regrets. See the [Kuhn probe](results/kuhn_advantage_probe_seed42/report.md)
and [Leduc probe](results/leduc_advantage_probe_seed42/report.md). The Leduc
model was fitted on 890 of 936 information sets; rare and unseen states cause
larger individual policy errors than the exact exploitability gap suggests.

The sample collector follows the data flow in the
[Deep CFR paper](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf);
the balanced offline policy fit is a diagnostic choice for this small game.

## Online Deep CFR

`python -m src.training.train_deep_cfr --game kuhn` now runs the online loop.
Two advantage networks choose current strategies through regret matching. In
each iteration, external sampling collects action advantages for each player
and current strategies at opponent nodes. Each player's advantage network is
then retrained from scratch on its reservoir, using the sample's iteration as
a weight. A separate neural average policy is fitted from the weighted
strategy reservoir at the end. `--game leduc` uses the same algorithm.

The run saves the average policy, both advantage models, and an equal-traversal
tabular MCCFR control. Exact exploitability is computed for both policies.
`python -m src.evaluation.deep_cfr_benchmark` repeats both games with seeds
42–44 and writes a [paired report](results/deep_cfr_benchmark/report.md),
JSON, and comparison plot. The default run uses 40 outer iterations with 50
traversals per player per iteration. Neural fitting takes extra time, so this
comparison matches **traversals**, not wall-clock time. The tabular control
uses vanilla MCCFR, while the neural memories weight samples by iteration;
the comparison measures practical performance at a fixed sampling budget,
not a pure approximation-error difference. The saved models are usable for
inference; exact training resumption would also require reservoir and RNG
states, which are not checkpointed.

At the default 2,000 traversals per player, the three-seed mean exact
exploitability is **0.0540** for the neural average policy versus **0.0201**
for tabular MCCFR in Kuhn, and **1.6954** versus **0.7754** in Leduc. The
iteration-weighted average of Deep CFR's sampled strategy memory is **0.0529**
in Kuhn and **1.6801** in Leduc, close to its neural policy. This points to
the advantage-network-guided traversals as the main gap at this training
budget, rather than final policy fitting. Leduc strategy samples cover
911–935 of 936 information sets across the three seeds, and the exact
evaluator includes the unseen states. These are early CPU-scale results,
not evidence that online Deep CFR has caught tabular CFR in these small games.

Training the advantage networks longer changes that result. Running
`python -m src.evaluation.deep_cfr_benchmark --games leduc --value-steps 500 --output results/deep_cfr_benchmark_value500 --checkpoint-dir checkpoints/deep_cfr_benchmark_value500`
at the same 2,000 traversals per player gives Leduc mean exploitability
**0.6600 ± 0.0960**, compared with **0.7754 ± 0.0334** for tabular MCCFR;
all three neural seeds are lower at this fixed traversal count. See the
[500-step Leduc report](results/deep_cfr_benchmark_value500/report.md).
This is much more computationally expensive: neural training takes about
50–53 seconds per seed, versus about 2 seconds for tabular MCCFR. The
existing full-tree Leduc CFR reference remains much stronger at **0.02785**
exploitability after 2,000 iterations.
The strategy reservoirs cover 887–898 of 936 information sets, so unseen
states remain a material limitation. With 500 value steps, seed-42 Kuhn
improves from 0.0732 to 0.0582 exploitability but remains above tabular
MCCFR's 0.0213 at the same traversal count.

References: [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning)
for the standard DQN components and
[PyTorch checkpoint documentation](https://docs.pytorch.org/tutorials/beginner/saving_loading_models)
for state-dictionary saving/loading. The game-specific learner-turn transitions
and legal-action masks are implemented explicitly here.
