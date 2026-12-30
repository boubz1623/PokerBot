# Poker RL

Train a poker bot with PyTorch, play against it in your browser, and measure how much an opponent can win by exploiting its strategy.

The project focuses on **heads-up fixed-limit Texas Hold'em**. Kuhn and Leduc poker provide smaller games where you can calculate an opponent's best response exactly.

## Play Hold'em

Run these commands from the project root in PowerShell with Python 3.13.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

Train a small bot on your CPU with Deep Counterfactual Regret Minimization (Deep CFR), then start the game. If you already have a trained policy, skip training and pass its path to `--checkpoint`.

```powershell
& $python -m src.training.train_holdem_deep_cfr
& $python -m src.interface.holdem_app --checkpoint checkpoints/holdem_deep_cfr/average_policy.pt
```

Open [localhost:5001](http://127.0.0.1:5001). Bets are 2 chips preflop and on the flop, then 4 chips on the turn and river. The button alternates each hand. Press `Ctrl+C` in PowerShell to stop the server.

Git ignores model weights (`.pt`). Use `average_policy.pt` to play and `trainer_latest.pt` to resume training with `--resume-from`.

## Evaluate the bot

```powershell
& $python -m src.evaluation.holdem_benchmark checkpoints/holdem_deep_cfr/average_policy.pt --pairs 1000
```

The bot plays each deal from both seats with the same cards and board. The benchmark reports net chips per hand against four playing styles — random, check/call, aggressive, and hand-aware.

The [local best-response evaluation](src/evaluation/holdem_exploitability.py) tests how much an opponent can win by simulating different moves. In the [training experiments](results/holdem_coverage_scaling_report.md), the opponent won the least against the bot that explored ten times as many game-tree paths.

## Play Kuhn poker

```powershell
& $python -m src.training.train_deep_cfr --game kuhn
& $python -m src.interface.app --checkpoint checkpoints/kuhn_deep_cfr_seed42/average_policy.pt
```

Open [localhost:5000](http://127.0.0.1:5000). The same trainer supports `--game leduc`.

## Explore the project

| Task | Where to start |
| --- | --- |
| Inspect the rules and what each player can see | [Game environments](src/env/) and [state encoders](src/rl/) |
| Follow a training iteration | [Deep CFR](src/training/train_deep_cfr.py) and [Hold'em training](src/training/train_holdem_deep_cfr.py) |
| Compare neural and tabular strategies | [Kuhn and Leduc benchmarks](results/deep_cfr_benchmark/report.md) |
| Run the tests | `& $python -m unittest discover -s tests` |
