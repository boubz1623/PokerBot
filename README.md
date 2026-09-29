# Poker RL — Kuhn, Leduc, and heads-up Hold'em

An educational Python project progressing toward PyTorch reinforcement learning.
Milestone 1 contains a tested game environment, a random agent, and a reproducible
simulation. Milestone 2 adds a small PyTorch DQN trained against the random agent,
with replay, a target network, checkpoints, and separate evaluation.
Later experiments add frozen-opponent self-play, exact strategy analysis,
tabular CFR, Neural Fictitious Self-Play (NFSP), fixed-limit Leduc poker, and
a local browser game against a trained Kuhn Deep CFR policy. The next
environment is two-player fixed-limit Texas Hold'em.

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
.\.venv\Scripts\python.exe -m src.interface.app
.\.venv\Scripts\python.exe -m src.evaluation.holdem_random_vs_random --games 10000 --seed 42 --output results/holdem_random_vs_random_seed42.json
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
  env/holdem_poker.py               Heads-up fixed-limit Texas Hold'em rules and hand ranking
  agents/random_agent.py           Uniform legal-action policy
  agents/equilibrium_agent.py      Published mixed Kuhn equilibrium
  agents/cfr_agent.py              Saved tabular mixed CFR policy
  agents/leduc_cfr_agent.py        Saved tabular Leduc CFR policy
  agents/dqn_agent.py              PyTorch network, learning, checkpoints
  agents/neural_policy.py          Legal-action stochastic neural policy
  agents/advantage_network.py      Sampled-regret PyTorch regressor
  agents/sd_cfr_policy.py          Saved per-iteration strategy policy (Single Deep CFR)
  rl/encoding.py                  Nine-input information-set encoding
  rl/leduc_encoding.py            Leduc private/public-history encoding
  rl/holdem_encoding.py           Hold'em private/public-history encoding
  rl/replay_buffer.py             Replay memory and transition records
  rl/reservoir_buffer.py          Uniform history of best-response decisions
  rl/traversal_buffer.py          Bounded MCCFR sample reservoirs, with optional
                                  street-stratified sampling
  training/transitions.py         Learner-turn transition construction
  training/train_dqn.py           Training, checkpoint metrics, plots
  training/train_self_play.py     Frozen-opponent pool and self-play training
  training/train_cfr.py           Full-tree CFR, evaluation, and plot
  training/train_leduc_cfr.py     Full-tree Leduc CFR reference
  training/train_mccfr.py         External-sampling CFR and sample collection
  training/train_advantage_probe.py Offline neural sample check
  training/train_deep_cfr.py      Online sampled neural CFR (Kuhn/Leduc); shared
                                  opponent-exploration and VR-MCCFR baseline logic
  training/train_holdem_deep_cfr.py Hold'em Deep CFR trainer: fallback/stratification/
                                  exploration options, resumable snapshots, parallel
                                  traversal collection (--workers)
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
  evaluation/holdem_random_vs_random.py   Hold'em random-play rule check
  evaluation/holdem_pokerkit_crosscheck.py Independent PokerKit rule cross-check
  evaluation/holdem_benchmark.py   Paired fixed-opponent benchmark and AIVAT-lite
                                  control-variate correction
  evaluation/holdem_coverage.py   Street/aggression coverage diagnostic from saved
                                  reservoirs (no new traversals)
  evaluation/holdem_learning_curve.py Multi-seed training campaign and held-out
                                  evaluation
  evaluation/holdem_policy_fit.py Average-policy imitation error probe
  evaluation/holdem_reselection.py Checkpoint reselection with a fresh validation budget
  evaluation/holdem_sd_cfr_campaign.py Single Deep CFR vs. distilled-policy comparison
  evaluation/holdem_exploitability.py Parallelized Local Best Response exploitability
                                  estimate (approximate, not exact solving)
  interface/app.py                  Local Flask Kuhn game and JSON API
  interface/holdem_app.py          Local Flask Hold'em game and JSON API
  interface/templates/             Browser game layouts (Kuhn and Hold'em)
  interface/static/                Browser interaction and styling (Kuhn and Hold'em)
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
tests/test_advantage_probe.py      Sample collection, neural probe, and stratified-
                                   sampling tests
tests/test_deep_cfr.py             Online traversal, benchmark, and VR-MCCFR
                                   baseline checks
tests/test_human_interface.py      Kuhn browser game state and card privacy checks
tests/test_holdem.py               Hold'em betting, privacy, payouts, and hand ranking
tests/test_holdem_pipeline.py      Hold'em encoding, benchmark, control-variate, and
                                   training-state checks
tests/test_holdem_exploitability.py Local Best Response correctness and
                                    parallelization checks
tests/test_holdem_interface.py     Hold'em browser game state and multi-street checks
tests/test_holdem_parallel_training.py Parallel traversal collection correctness
                                       and reservoir/baseline merging checks
results/                          Recorded simulation output
checkpoints/                      Model weights (ignored by Git); small JSON
                                  policy/manifest files alongside them are tracked
notebooks/                        Reserved for future analysis
requirements.txt                  PyTorch, NumPy, Matplotlib, Flask
requirements-validation.txt       Optional PokerKit cross-check dependency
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

Next came broader fixed-opponent evaluation and multiple training seeds. All neural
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

## Human vs AI browser game

The local interface plays Kuhn Poker against the retrained seed-44 PyTorch Deep
CFR average policy. See the [retraining report](results/retrained_kuhn_deep_cfr/report.md)
for the three-seed comparison and exact evaluation. Start it from the project
root with `python -m src.interface.app`, then open `http://127.0.0.1:5000`.
The command accepts `--checkpoint` and `--port` if needed. The selected
`.pt` checkpoint is ignored by Git, so it must be copied separately when
moving the interface to another machine.

The browser shows your private card, the pot, legal actions, action history,
and session net chips. The AI's card is revealed at showdown and remains hidden
after a fold. Seats alternate each hand. Game state and the AI card remain in
server memory; the browser cookie contains only an opaque session ID. The score
resets when the local server stops. The JSON endpoints are `/api/state`,
`/api/action`, and `/api/new-hand`. The server binds to localhost only.

A second, separate interface (`src.interface.holdem_app`) plays heads-up
fixed-limit Hold'em against a saved checkpoint (either a PyTorch `.pt`
average policy or a `.json` SD-CFR manifest). Start it with
`python -m src.interface.holdem_app`, then open `http://127.0.0.1:5001`
(a different default port so it can run alongside the Kuhn interface).
`--checkpoint` and `--port` work the same way; it defaults to
`checkpoints/holdem_deep_cfr_seed42/average_policy.pt`. Bet and raise sizes
are fixed by the fixed-limit rules (2 chips preflop/flop, 4 turn/river) --
there is no sizing choice for either player, only whether to make that fixed
bet. Your seat stays fixed across hands; the environment's own button
rotation (not a manual seat swap) is what alternates you between the button
and the big blind, which matters because the big blind's post-limp check is
the only preflop check either player ever sees. The JSON endpoints mirror
the Kuhn interface's (`/api/state`, `/api/action`, `/api/new-hand`), with
Hold'em-specific fields for hole cards, community cards, street, and
showdown hand categories.

## Heads-up fixed-limit Texas Hold'em environment

**Current status, for anyone not reading the full chronological account
below:** the environment, encoding, and a CPU-scale Deep CFR trainer all
work and are tested. Training data is heavily skewed toward the river by a
mechanical property of external sampling (2.0% of samples are preflop
versus 74.7% river), which was the main obstacle found. Several fixes were
tried -- more traversals, street-stratified value-fitting, off-policy
opponent exploration with a variance-reduction correction, Single Deep CFR,
combinations of these -- and measured honestly, including against an added
exploitability estimator (not just fixed-opponent payoff), which is what
finally settled the question. **Only scaling the traversal budget shows
confident evidence of reducing exploitability**; the cheaper fixes helped
against specific fixed opponents without reliably making the policy more
robust. `--workers` parallelizes traversal collection so larger budgets are
affordable to test. The playable reference checkpoint remains
`checkpoints/holdem_deep_cfr_seed42/average_policy.pt`; no later checkpoint
has been established as a clear replacement. See [the full exploitability
analysis](results/holdem_coverage_scaling_report.md) for the details and
caveats behind that conclusion.

`src.env.holdem_poker.HoldemPoker` deals two private cards per player from a
52-card deck and reveals the flop (three cards), turn (one), and river (one)
after the corresponding betting rounds. The button posts a one-chip small
blind and acts first preflop; the other player posts a two-chip big blind and
acts first on later streets. The button alternates on repeated `reset()` calls.
Bets and raises are two chips preflop and on the flop, and four chips on the
turn and river. There can be three raises in either early round and four in
either later round. This follows [Appendix A of the Deep CFR paper](https://arxiv.org/html/1811.00164v3).

An observation contains only that player's two hole cards, currently
revealed community cards, public history, contributions, pot, and legal
actions. The opponent's cards and future community cards stay inside the
environment. `step()` returns net chip rewards, including blinds and bets.
At showdown the best five-card hand from seven cards wins, with ties splitting
the pot. The evaluator covers all nine standard hand categories and the
five-high ace straight. `reset(cards=...)` accepts nine distinct cards in
player-0, player-1, then board order for deterministic rule checks.

The recorded [10,000-hand random run](results/holdem_random_vs_random_seed42.json)
terminated every hand with legal actions and zero-sum rewards; seats held the
button equally often. The hand evaluator's category counts were also checked
over all 2,598,960 five-card combinations. This milestone establishes the
game and a simulation baseline. Burn cards and stack/all-in rules are omitted
from this fixed-limit teaching environment.

## Hold'em training and evaluation

The optional independent validation dependency is in
`requirements-validation.txt` (`pokerkit==0.7.6`). Install it in the project's
virtual environment, then run:

```powershell
.\.venv\Scripts\python.exe -m ensurepip --upgrade
.\.venv\Scripts\python.exe -m pip install -r requirements-validation.txt
.\.venv\Scripts\python.exe -m src.evaluation.holdem_pokerkit_crosscheck --hands 1000 --seed 42 --output results/holdem_pokerkit_crosscheck_seed42.json
```

This replays identical deals and actions through PokerKit's fixed-limit
Hold'em implementation. It checks the actor, legal actions, contributions,
final chip payouts, and seven-card hand ordering. Sixteen directed hands cover
both seats, wins, ties, folds, and each street's betting cap. The recorded
[cross-check](results/holdem_pokerkit_crosscheck_seed42.json)
passed all 1,000 seeded random hands and the directed hands. PokerKit's street
caps are configured to match this environment's (3, 4, 5, 5) total bet/raise
actions; these correspond to the raise rules in [Deep CFR Appendix A](https://arxiv.org/html/1811.00164v3).

`src.rl.holdem_encoding` gives the neural models only the player's two private
cards, visible community cards, button/seat, public betting history, chip
amounts, and legal-action mask. It preserves which board cards arrived on the
flop, turn, and river. Opponent cards and unrevealed board cards cannot enter
the encoding. The maximum street history is seven actions (a check, bet, four
raises, and call). Versioned model checkpoints reject incompatible encodings.

To train the first CPU-scale sampled self-play policy:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_holdem_deep_cfr --iterations 10 --traversals-per-player 10 --value-steps 100 --policy-steps 500 --eval-pairs 100 --output results/holdem_deep_cfr_seed42 --checkpoint-dir checkpoints/holdem_deep_cfr_seed42
```

The trainer samples a deal and button, explores every action for the traversing
player, samples opponent actions, trains separate advantage networks, then
fits a neural average policy. This follows the external-sampling structure of
the [Deep CFR paper](https://arxiv.org/html/1811.00164v3), at a much smaller
compute budget. `average_policy.pt` is the playable policy;
`trainer_latest.pt` saves the advantage networks, compressed reservoirs,
iteration counts, optimizer states, and random states. The training snapshot
is written atomically every five iterations by default. `--resume-from`
continues from that snapshot with the same training settings and a larger
`--iterations` target. A temporary reservoir random state is used when fitting
evaluation policies, so evaluation does not alter the continuing run. The
`.pt` files are ignored by Git; copy them separately to resume on another
computer.

To evaluate any Hold'em checkpoint on paired deals with the candidate in each
seat, against random, always-check/call, always-bet/raise, and a hand-aware
fixed opponent:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.holdem_benchmark checkpoints/holdem_deep_cfr_seed42/average_policy.pt --pairs 1000 --seed 1042 --output results/holdem_deep_cfr_seed42/benchmark_1000_pairs.json
```

Use `--candidate-baseline random` without a checkpoint to measure the random
control with the same deal-pair method. The recorded
[random control](results/holdem_baseline_benchmark_seed1042.json) scored
-0.13 chips/hand against another random player.

The benchmark reports net chips per hand, separate seat results, action
frequencies, and an approximate 95% interval based on deal pairs. Exact
Hold'em exploitability is not computed. On the recorded 10-iteration seed-42
run, the policy earned **+3.21 chips/hand against random**, **+0.16 against
check/call**, and **-2.79 against the aggressive baseline** over 2,000 hands
per opponent. See the [training metrics](results/holdem_deep_cfr_seed42/metrics.json)
and [larger benchmark](results/holdem_deep_cfr_seed42/benchmark_1000_pairs.json).
This is an initial trainable baseline, not a competitive Hold'em strategy.

## Multi-seed Hold'em training campaign

The following command trains three seeds to 400 sampled traversals per player,
saving policies and a resumable training snapshot every 100 traversals. It
uses 200 deal pairs for checkpoint validation and 1,000 separate deal pairs
for the selected policy's held-out test. It also benchmarks against the earlier
seed-42 policy. Run the same command with a larger `--iterations` value to
continue from each seed's latest snapshot.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.holdem_learning_curve --seeds 42 43 44 --iterations 20 --traversals-per-player 20 --value-steps 100 --policy-steps 500 --checkpoint-every 5 --validation-pairs 200 --test-pairs 1000 --opponent-checkpoint checkpoints/holdem_deep_cfr_seed42/average_policy.pt --output results/holdem_learning_curve_seed42_44 --checkpoint-dir checkpoints/holdem_learning_curve_seed42_44
```

The recorded [report](results/holdem_learning_curve_seed42_44/report.md),
[plot](results/holdem_learning_curve_seed42_44/learning_curve.png), and
[full data](results/holdem_learning_curve_seed42_44/summary.json) include all
seeds and checkpoints. The selected checkpoints were iterations 5, 10, and 15.
Their held-out mean was **+2.64 chips/hand vs random**, **-0.33 vs check/call**,
**-2.74 vs aggressive**, **-1.38 vs hand-aware**, and **-0.84 vs the earlier
policy**. The earlier policy on the same test deals scored **-3.97 vs
aggressive** and **-0.95 vs hand-aware**. More sampling improved one matchup
but did not give consistent strength across opponents. These budgets are tiny
beside the [Deep CFR paper's large-game experiments](https://arxiv.org/html/1811.00164v3);
the result diagnoses this CPU-scale implementation and training setup.

## Hold'em training ablation

The trainer now accepts `--negative-regret-fallback uniform|argmax` and
`--probe-fraction` (default 0.1). The argmax option chooses the highest
predicted regret when every legal action has a nonpositive prediction, with
equal-probability tie breaking. Uniform retains the previous behavior and
remains the default. The probe fraction withholds traversal advantage samples
from fitting and reports per-seat, per-street squared error, zero-prediction
error, and best-action agreement at each checkpoint. Training snapshots save
the probe memory and random state. To resume a snapshot from before this
change, use `--negative-regret-fallback uniform --probe-fraction 0`.

The [three-seed ablation report](results/holdem_ablation_report.md) compares
uniform/100, argmax/100, and argmax/500 value-fitting steps at the same
traversal budget. It also reselects the saved checkpoints with 1,000 new
validation deal pairs and tests them on another 1,000. More value fitting
greatly improved held-out advantage prediction, but neither argmax fallback
nor extra fitting consistently improved all opponents or beat the earlier
policy head to head. The earlier checkpoint remains the playable reference.
An exploratory 2,000-step average-policy refit improved imitation on one
saved strategy reservoir, but its paired benchmark also traded away some
performance against the aggressive opponent. The report contains those
results and the fresh test seed.

## Single Deep CFR

`src.agents.sd_cfr_policy`/`src.evaluation.holdem_sd_cfr_campaign` test
whether the final distillation step -- fitting one neural average policy
from the whole sampled-strategy reservoir -- was itself the bottleneck.
Single Deep CFR (Steinberger, 2019) skips that step: it saves every
iteration's per-seat strategy and, at the start of each hand, samples one of
them with iteration-weighted probability, using it for the whole hand
instead of a single distilled network. Three matched seeds trained both
variants from the same runs and compared them on identical paired deals
against the distilled policy and the earlier checkpoint. The
[report](results/holdem_sd_cfr_seed42_44/report.md) found no improvement:
mean difference from the distilled policy against the earlier checkpoint was
a negligible +0.056 chips/hand, and Single Deep CFR lost the paired
comparison with that checkpoint on all three seeds (-1.056, -2.052, -1.421).
Removing the distillation step did not close the gap, which pointed the
investigation at training-data coverage instead -- see the next section.

## Hold'em training-data coverage and two interventions

Every ablation variant lost 1-4 chips/hand to a fixed always-bet/raise
opponent regardless of fallback or value-fitting steps, which pointed at a
data-coverage problem rather than network capacity. `src.evaluation.holdem_coverage`
decodes a trainer's saved reservoirs and buckets samples by street and by
bet/raise count already in the current street, without any new traversals.
Across the three argmax/500 ablation seeds, preflop -- the one street every
hand passes through -- supplied only **2.0%** of advantage-network training
samples, versus **74.7%** for the river. This is a mechanical consequence of
external sampling with full traverser-action expansion in a four-street
game: every branch the traverser's own actions open up on an earlier street
gets fully re-expanded on every later street, so sample counts multiply
toward the river independent of how informative each street is.

Two interventions were tried at this fixed diagnosis. Scaling the sampled
traversal budget 10x (same architecture, uniform fallback, 500 value steps,
20 iterations, 3 seeds) raised mean payoff against random from +0.87 to
+2.00, cut the loss against the aggressive opponent from -4.76 to -2.83, and
was the first variant in this project whose paired 95% interval against the
earlier checkpoint straddled zero on all three seeds, rather than losing
confidently. Hand-aware performance did not improve. This costs roughly 10x
the traversal wall-clock time.

Separately, `DeepCFRTrainer` now accepts `opponent_exploration` (`--opponent-exploration`
on the Hold'em trainer and learning-curve CLIs, default `0.0`, exact prior
on-policy sampling when unset). It mixes `epsilon` of uniform exploration
into which branch is sampled at opponent-owned nodes during traversal, with
an importance-sampling correction on the returned value so it stays an
unbiased external-sampling estimator at every epsilon. Tests confirm it
measurably raises the share of sampled advantage examples that face 2+
raises in the current street. At `epsilon=0.3` and the original (non-scaled)
traversal budget, that shift did not translate into a stronger policy: every
non-random matchup got slightly worse, most likely because the
importance-weighted corrections add variance to the traverser's regret
estimates at a budget too small to absorb it.

A third, cheaper option changes nothing about traversal collection and
instead changes which already-collected samples the value network trains
on. `TraversalReservoir.sample()` now accepts a `stratify_key`; the Hold'em
trainer's `--stratify-advantage-by-street` uses it to draw each value-fitting
batch with roughly equal representation across the four streets via
water-filling, at zero extra traversal cost. At the original 20-traversal
budget it recovered about 40% of 10x scaling's improvement against the
aggressive opponent (-4.76 to -3.92 chips/hand, versus -4.76 to -2.83 for
10x scaling), though the effect was seed-dependent and did not reach 10x
scaling's result of tying the earlier checkpoint. A bigger card/network
representation remains deferred, since traversal scaling and stratification
-- both changes with no architecture change -- produced the only results so
far that closed part of the gap with the earlier checkpoint. Combining
stratification with a larger traversal budget is untried and the most
promising next step. See the [full report](results/holdem_coverage_scaling_report.md).

## Measuring exploitability, not just fixed-opponent payoff

Every result above is against a handful of fixed opponents, which cannot
distinguish "genuinely more robust" from "better against these five
specific styles." `src.evaluation.holdem_exploitability` adds **Local Best
Response** (LBR; Lisy & Bowling, 2017): a Monte Carlo lower bound on
exploitability that determinizes the hidden cards consistent with what a
responder has actually observed, tries every legal action via rollout
against the real candidate policy, and greedily picks the best -- no full
game-tree solve required. `holdem_benchmark`/`holdem_exploitability` also
gained an "AIVAT-lite" `--control-variate` correction (a cheap deterministic
showdown-equity baseline, same control-variate math as the training-side
VR-MCCFR baseline) that narrows CIs by a modest, consistent ~4-5% at no
extra sampling cost.

At a small pair budget the LBR ranking was too noisy to trust and reshuffled
between runs. `evaluate()` gained a `--workers` option (deals split across
independent processes; embarrassingly parallel, no shared state to merge)
that made a decisive 1000-pair rerun practical. The settled result: **10x
traversal scaling is the only fix with confident evidence of reducing
exploitability** -- its confidence interval does not overlap the no-fixes
baseline's at all. Street-stratified value-fitting and VR-MCCFR-corrected
exploration both produced real fixed-opponent gains earlier in this report
that did **not** carry over to a confident exploitability improvement at
this budget. See [the full exploitability
analysis](results/holdem_coverage_scaling_report.md#8-exploitability-what-actually-reduces-it-local-best-response).

Since traversal budget is the substantiated lever, `HoldemDeepCFRTrainer`
now also accepts `workers` (`--workers` on the trainer and learning-curve
CLIs, default `1` = the unchanged single-process path) to parallelize
traversal *collection* itself: each worker traverses an independent share
with its own model-weight snapshot and RNG stream, and the main process
merges the raw samples into its own reservoirs (which do the real,
statistically valid reservoir sampling). This is an explicit,
documented tradeoff -- workers > 1 is seeded but not bitwise-identical to
`workers=1`, since each worker draws from an independent stream -- kept
strictly opt-in. Measured speedup is real but sub-linear (process-spawn and
per-worker PyTorch import overhead cut into the theoretical gain), roughly
1.2-1.9x at the batch sizes tested here rather than scaling with worker
count.

References: [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning)
for the standard DQN components and
[PyTorch checkpoint documentation](https://docs.pytorch.org/tutorials/beginner/saving_loading_models)
for state-dictionary saving/loading. The game-specific learner-turn transitions
and legal-action masks are implemented explicitly here.
