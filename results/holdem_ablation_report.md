# Hold'em fallback and value-fitting ablation

Three seeds (42, 43, 44), 20 iterations, 20 traversals per player per
iteration, the same 128-unit network, and 10% held-out advantage samples.
Policies were fit for 500 steps. Each row below is the mean of the three
policies selected within their seed; values are net chips per hand.

## Original selection

Checkpoints selected by worst non-random opponent payoff on 200 validation
deal pairs (seed 51001), then tested on 1,000 separate pairs (seed 91001).

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform fallback, 100 value steps | +2.607 | -0.307 | -2.299 | -1.298 | +0.048 |
| Argmax fallback, 100 value steps | +4.018 | -0.305 | -2.222 | -1.760 | +0.401 |
| Argmax fallback, 500 value steps | +1.758 | -0.241 | -2.632 | -1.024 | -0.925 |

The argmax fallback helped some matchups and hurt hand-aware play. Extra value
fitting helped the hand-aware matchup but hurt the direct matchup with the
earlier policy. None dominated all opponents.

## Reselection with more validation deals

The saved checkpoints were reselected using 1,000 new validation pairs
(seed 52001) against aggressive, hand-aware, and the earlier policy. The
selected policies were then tested on 1,000 fresh pairs (seed 92001).

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform fallback, 100 value steps | +1.832 | -0.865 | -3.240 | -1.757 | -0.758 |
| Argmax fallback, 100 value steps | +3.095 | -0.782 | -3.917 | -2.418 | -0.347 |
| Argmax fallback, 500 value steps | +1.738 | -0.450 | -3.245 | -1.745 | -0.968 |
| Earlier policy (same deals) | +2.329 | -0.932 | -6.109 | -1.688 | n/a |

The 1,000-pair validation selected different iterations for several seeds.
The fresh test also changed the apparent ranking. New runs improved the
aggressive matchup relative to the earlier policy but did not consistently
beat that policy directly or improve the hand-aware matchup.

## Advantage-network diagnostics

Ten percent of traversal advantage examples were withheld from fitting. At
iteration 20, across both seats and all three seeds, sample-weighted MSE
relative to predicting zero was 0.544 (uniform/100), 0.573 (argmax/100), and
0.176 (argmax/500). Best-action agreement on those same samples was 37.2%,
39.3%, and 76.1%, respectively. The held-out examples are collected from each
run's own changing self-play distribution, so these are diagnostics rather
than matched-sample estimates of a training-step effect. They suggest the
500-step value networks fit their sampled targets substantially better, while
stronger value fit alone did not yield a reliably stronger playable policy.

These fixed-opponent matchups are noisy and do not measure exploitability.
No new checkpoint replaces the earlier one. The paper-style fallback remains
available through `--negative-regret-fallback argmax`; uniform remains the
default.

## Average-policy fit probe

For the argmax/500 seed-43 final trainer, 500 policy-fitting steps yielded a
strategy-sample weighted MSE of 0.0279, versus 0.1995 for uniform predictions.
Refitting the same saved strategy memory from scratch for 2,000 steps reduced
that error to 0.0124. On a fresh 1,000-pair test (seed 93001), the original
and refitted policies respectively scored +1.802/+2.130 against random,
+0.215/+0.303 against check/call, +0.657/-0.151 against aggressive,
-0.821/-0.807 against hand-aware, and +0.520/+0.671 against the earlier
checkpoint. This is one seed and one additional fitting budget; it improves
imitation but still trades off opponent performance. The sampled-strategy
error is measured on reservoir examples used for fitting, so it is an
in-sample diagnostic.

Data: [uniform/100](holdem_ablation_uniform100/summary.json),
[argmax/100](holdem_ablation_argmax100/summary.json),
[argmax/500](holdem_ablation_argmax500/summary.json),
[reselection](holdem_ablation_reselection.json), and
[earlier-policy test](holdem_ablation_old_policy_seed92001.json).
The policy probe and paired tests are under
[argmax/500 seed 43](holdem_ablation_argmax500/seed43/).
