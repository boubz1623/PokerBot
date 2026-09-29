# Retrained Kuhn Deep CFR policy

Three independent PyTorch Deep CFR runs were trained on this computer for the
first human-vs-AI Kuhn interface. Training used Python 3.13.0, PyTorch
2.14.0+cpu, NumPy 2.5.3, and the existing `src.training.train_deep_cfr` code.

The method follows the average-strategy policy construction in Brown et al.,
[Deep Counterfactual Regret Minimization](https://arxiv.org/abs/1811.00164).
Heinrich and Silver's [Neural Fictitious Self-Play](https://arxiv.org/abs/1603.01121)
is a relevant alternative already implemented in this repository. The
network remains intentionally small for this educational Kuhn experiment.

Each run used 40 outer iterations, 50 external-sampling traversals per player
per iteration, 100 advantage fitting steps per player per iteration, 1,000
average-policy fitting steps, batch size 128, and reservoir capacity 100,000.
All 12 Kuhn information sets appeared in the strategy memory of every run.

| Seed | Neural policy exploitability | Sampled average | Tabular MCCFR control |
| ---: | ---: | ---: | ---: |
| 42 | 0.073198 | 0.065456 | 0.021259 |
| 43 | 0.053899 | 0.052942 | 0.020711 |
| 44 | **0.050625** | 0.054807 | 0.018334 |

Lower exploitability is better. Values are exact for the full Kuhn tree and
use this repository's seat-balanced *average* definition; the Deep CFR paper
reports a *total* definition. Neural and tabular runs have equal traversal
counts, while neural fitting takes additional time.

The selected playable policy is
`checkpoints/retrained_kuhn_deep_cfr/seed44/average_policy.pt`, chosen by the
lowest neural exploitability across these three seeds. Reloading that file
with `NeuralPolicy.load` gave an exact seat-balanced payoff of +0.171763 chips
per hand against uniform random play and -0.027519 against the repository's
20,000-iteration CFR reference. Its exact exploitability was 0.050625.

The per-seed `metrics.json` files record settings, checkpoint paths, timing,
and exact evaluation. The `.pt` files are ignored by Git, so copy the selected
file separately if moving the interface to another computer.
