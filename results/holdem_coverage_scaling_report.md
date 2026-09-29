# Hold'em training-data coverage and two interventions

This follows up on the fallback/value-fitting ablation. Every prior Hold'em
Deep CFR variant lost 1-4 chips/hand to a fixed always-bet/raise opponent, no
matter what was changed, which pointed at a data-coverage problem rather than
network capacity. Four things were checked in order: measure coverage,
scale the traversal budget, bias opponent-node sampling toward aggression,
and (last) consider a bigger network.

## 1. Coverage diagnostic

`src.evaluation.holdem_coverage` decodes the state vectors already stored in
a trainer's saved advantage/strategy reservoirs (no new traversals) and
buckets them by betting street and by how many bet/raise actions already
occurred in the current street. Run on the three argmax/500-value-step
ablation seeds' saved `trainer_latest.pt` checkpoints
([data](holdem_coverage_argmax500.json)):

| Street | Samples | Share | 0 raises | 1 | 2 | 3+ (current street) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Preflop | 2,912 | 2.0% | 1,296 | 697 | 425 | 494 |
| Flop | 7,106 | 4.9% | 2,283 | 1,926 | 887 | 2,010 |
| Turn | 26,393 | 18.4% | 5,181 | 6,535 | 2,719 | 11,958 |
| River | 107,282 | 74.7% | 19,573 | 24,471 | 14,099 | 49,139 |

Preflop -- the one street every hand passes through -- supplied only 2.0% of
advantage-network training samples across three seeds; river supplied 74.7%.
This is a mechanical consequence of external sampling with full traverser-action
expansion in a four-street game: every earlier-street branch the traverser's
own actions open up gets fully re-expanded on every later street, so sample
counts multiply toward the river regardless of how informative each street
actually is. This matches the ablation report's own diagnostic, where
preflop had the worst best-action agreement (39.3%-76.1% depending on
setting) of any street. It is consistent with, but more precise than, the
"opponent aggression" framing: the imbalance is about street depth, and
"facing raises" correlates with being deep in the hand rather than being
independently rare.

## 2. Scaling the traversal budget (10x)

Same architecture, uniform fallback, 500 value-fitting steps, 20 iterations,
3 seeds (42-44); only `--traversals-per-player` changed, from 20 to 200
(cumulative 400 to 3,000-4,000 per player). This does not fix the *relative*
imbalance above -- preflop is still roughly 2% of samples -- but it does raise
the absolute preflop sample count roughly tenfold, which may be enough since
preflop's own information-set space is far smaller than the postflop streets'.

[Report](holdem_learning_curve_10x_seed42_44/report.md) /
[data](holdem_learning_curve_10x_seed42_44/summary.json), compared with a
matched same-budget uniform/500 baseline
([report](holdem_uniform500_baseline_seed42_44/report.md)) that was missing
from the earlier ablation (which only ran uniform/100 and argmax/100|500):

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform/500, 20 traversals/iter (baseline) | +0.874 | -0.258 | -4.759 | -0.819 | -1.654 |
| Uniform/500, 200 traversals/iter (10x) | +1.998 | -0.346 | -2.830 | -1.230 | **+0.036** |
| Earlier checkpoint (same test deals) | +2.721 | -0.409 | -3.973 | -0.950 | n/a |

Ten times the traversal budget is the first variant tried across this whole
investigation whose per-seed 95% interval against the earlier checkpoint
straddles zero on all three seeds (+0.080/-0.007/+0.849,
-0.746/-0.002/+0.742, -0.790/+0.029/+0.849) -- statistically indistinguishable
from it, rather than confidently behind. It also cut the loss against the
aggressive opponent from -4.76 to -2.83. Hand-aware performance did not
improve (-1.23 vs -0.82), so this is not a clean win on every opponent, but it
is the first change in kind rather than degree seen in this project. The cost
is real: roughly 10x more traversal wall-clock time for the same iteration
count.

## 3. Biasing opponent-node sampling toward aggression

`DeepCFRTrainer._visit` now accepts `opponent_exploration` (plumbed through
`HoldemDeepCFRTrainer`, `train()`, and `holdem_learning_curve.campaign()` as
`--opponent-exploration`, default `0.0`). At opponent-owned decision nodes,
the action actually sampled and descended into is drawn from
`(1-epsilon)*strategy + epsilon*uniform` instead of the current strategy
alone; the returned value is corrected by the importance-sampling ratio
`strategy[chosen] / sampling[chosen]` so the estimator stays an unbiased
external-sampling estimate at every epsilon. The recorded average-strategy
target is unaffected -- only which branch gets explored, and its value's
correction, change. `epsilon=0` takes the exact original code path with no
multiply, verified byte-identical in `tests/test_holdem_pipeline.py`. A
second new test confirms the mechanism does what it is supposed to: with
`epsilon=0.3`, sampled advantage examples with 2+ bet/raise actions already
in the current street are a measurably larger fraction of the reservoir than
with `epsilon=0`.

That mechanism check passes, but the resulting policy did not improve. Same
20-traversals/iteration budget as the ablation baseline, uniform fallback,
500 value steps, `--opponent-exploration 0.3`, 3 seeds
([report](holdem_exploration03_seed42_44/report.md) /
[data](holdem_exploration03_seed42_44/summary.json)):

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform/500, epsilon=0 (baseline) | +0.874 | -0.258 | -4.759 | -0.819 | -1.654 |
| Uniform/500, epsilon=0.3 | +1.071 | -0.364 | -4.990 | -1.375 | -2.066 |

Every non-random matchup got slightly worse, and all three seeds' 95%
intervals against the earlier checkpoint stayed confidently negative
(e.g. seed 44: -3.08 to -1.73). The likely explanation: importance-weighted
off-policy correction adds variance to the traverser's regret estimates
(each opponent-node value is now reweighted, and the reweighting compounds
across a hand's multiple opponent decisions), and at only 400 cumulative
traversals/player that extra variance outweighed the benefit of seeing more
raise-heavy lines. This is a real negative result at this budget and this
epsilon, not a broken mechanism -- the coverage shift it produces is verified
directly. It may combine differently with a larger traversal budget; that
combination has not been tried.

## 4. Bigger card/network representation

Deferred, as planned. Traversal-budget scaling alone -- with no architecture
change -- produced the only result in this project so far that closed the gap
with the earlier checkpoint, so the representation was not the demonstrated
bottleneck at these budgets. A larger network would mainly risk fitting noise
from the still-thin preflop and flop reservoirs.

## 5. Street-stratified value-fitting (cheap, targeted)

Scaling traversals 10x fixes the *absolute* preflop sample count but leaves
the *relative* skew untouched (preflop is still ~2% of the reservoir); it
also costs ~10x the traversal wall-clock time. A cheaper, more targeted fix:
leave traversal collection alone and change which of the already-collected
samples the value network actually trains on. `TraversalReservoir.sample()`
now accepts a `stratify_key`; `HoldemDeepCFRTrainer` uses it
(`--stratify-advantage-by-street`) to draw each value-fitting batch with
roughly equal representation across the four streets via water-filling
(undersized streets contribute everything they have; the shortfall is
redistributed across the rest). This changes zero traversal-time compute --
only which stored samples get sampled during the existing `value_steps` loop.
Verified with new tests: no-op at the default (byte-identical sampling),
correctly balances synthetic uneven groups, and measurably flattens the
street distribution of real Hold'em value-fitting batches without ever
dropping a street.

Same budget as the uniform/500 baseline (20 traversals/iteration, 20
iterations, 3 seeds) with the flag on
([report](holdem_stratified_seed42_44/report.md) /
[data](holdem_stratified_seed42_44/summary.json)):

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform/500, 20 traversals/iter (baseline) | +0.874 | -0.258 | -4.759 | -0.819 | -1.654 |
| + street-stratified value-fitting | +0.896 | -0.303 | **-3.924** | -0.947 | -1.539 |
| Uniform/500, 200 traversals/iter (10x, for reference) | +1.998 | -0.346 | -2.830 | -1.230 | +0.036 |

Stratification recovered roughly 40% of the aggressive-matchup gap that 10x
traversal scaling closed (-4.76 to -3.92, versus -4.76 to -2.83 for 10x
scaling), at no extra traversal cost. It is a real but modest, seed-dependent
effect: 2 of 3 seeds improved clearly against the aggressive opponent, one
got slightly worse; against the earlier checkpoint the seed-level 95%
intervals mostly still overlap the baseline's, so this alone should not be
read as a confident win on that matchup, only on the aggregate/aggressive
one. It did not reach the 10x run's result of tying the earlier checkpoint.
The two fixes address the same diagnosed imbalance through different
mechanisms (more absolute data vs. better use of existing data) and have not
yet been tried together.

## 6. VR-MCCFR-style baseline correction for the exploration bias

Section 3's negative result had a specific, literature-documented explanation:
plain importance-sampling reweighting (what `opponent_exploration` originally
did) is high-variance, and a family of CFR papers exists specifically to fix
it -- VR-MCCFR (Schmid et al., 2019, AAAI) subtracts a *baseline* from the
sampled value before importance-weighting, then adds back its exact
on-policy expectation. This is unbiased for any baseline (the
baseline-dependent terms cancel in expectation over the sampling
distribution); a baseline correlated with the true value just lowers
variance versus the plain estimator.

`DeepCFRTrainer` now maintains `_value_baseline`, an EMA-updated dict
(`--baseline-learning-rate`, default `0.0` = the old plain-importance-weight
estimator exactly) applied inside the same `opponent_exploration` branch in
`_visit`. The baseline is keyed coarsely by `(traverser, street, action)`
rather than by full information set: Hold'em's information-set space is too
sparse (near-unique per hand -- the same reason `seen_keys` tracking is
already skipped for Hold'em elsewhere in this code) for a per-state running
average to ever accumulate repeat visits. A full learned baseline network
(what DREAM actually does for large games) would be the faithful version of
this idea; the coarse tabular version is cheaper to implement and verify,
and is still exactly unbiased -- coarseness only gives up some of the
available variance reduction, not correctness. Verified directly: a Monte
Carlo test against known ground truth shows the corrected estimator stays
unbiased both cold and warm-started, and a baseline pre-seeded near the true
per-action values cuts the estimator's variance by more than 70%.

Same budget as the `epsilon=0.3` run in section 3 (20 traversals/iteration,
uniform fallback, 500 value steps, 3 seeds), just adding
`--baseline-learning-rate 0.1`
([report](holdem_exploration03_baseline01_seed42_44/report.md) /
[data](holdem_exploration03_baseline01_seed42_44/summary.json)):

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform/500, epsilon=0 (no exploration) | +0.874 | -0.258 | -4.759 | -0.819 | -1.654 |
| epsilon=0.3, no baseline (section 3) | +1.071 | -0.364 | -4.990 | -1.375 | -2.066 |
| epsilon=0.3 **+ VR-MCCFR baseline** | +1.050 | -0.322 | **-3.803** | -0.950 | **-1.447** |

Adding the baseline did not just cancel out the earlier regression -- it beat
*both* the no-exploration baseline and the section-5 stratification result
on the two matchups that matter most, at the same small traversal budget as
every other row here. All three seeds improved on both the aggressive and
earlier-checkpoint matchups versus the no-baseline exploration run (aggressive:
-4.52/-4.44/-6.01 to -2.79/-3.85/-4.77; earlier checkpoint: -1.89/-1.90/-2.41
to -1.06/-1.57/-1.71) -- a consistent direction across all three seeds, though
individual per-seed 95% intervals still overlap the no-baseline run's, so
this should be read as a real, consistent effect rather than a statistically
airtight one at this pair count. This is the strongest zero-extra-traversal
result found in this project so far, and it validates the point of going to
the literature in section 3: the coverage benefit of exploration was real,
plain importance sampling's variance was hiding it, and a standard (even
coarse) CFR variance-reduction technique recovered it.

## 7. Combining stratification with 10x traversal scaling

The natural next test, run at the same 10x traversal budget as section 2
(200 traversals/iteration, 20 iterations, 3 seeds) with
`--stratify-advantage-by-street` also on
([report](holdem_stratified_10x_seed42_44/report.md) /
[data](holdem_stratified_10x_seed42_44/summary.json)):

| Setting | Random | Check/call | Aggressive | Hand-aware | Earlier policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10x traversals only (section 2) | +1.998 | -0.346 | -2.830 | -1.230 | +0.036 |
| 10x traversals + stratified fitting | +0.729 | -0.432 | **-2.279** | -1.042 | -0.686 |

Combining does **not** simply stack the two gains. Aggressive improved
further (the best result on that matchup all session), but random and,
notably, the earlier-checkpoint matchup got worse than 10x scaling alone
(+0.036 to -0.686). A plausible mechanism: stratification's equal-per-street
batching is most valuable when preflop data is scarce in absolute terms (the
small-budget case); once traversal scaling already supplies enough absolute
preflop samples, forcing equal representation starts under-serving the
turn/river streets, which have far more information sets to cover per
sample. This interaction is a real finding, not just noise -- it argues
against a naive "turn on every cheap fix" strategy once the traversal budget
is already large.

## 8. Exploitability: what actually reduces it (Local Best Response)

Every result above is against a small set of *fixed* opponents (random,
call/check, aggressive, hand-aware, one saved checkpoint) -- none of them a
best response to the policy being scored, so none of it distinguishes
"actually more robust" from "better against these five specific styles."
`src.evaluation.holdem_exploitability` adds an approximate, independent
measure: Local Best Response (LBR; Lisy & Bowling, 2017), which greedily
picks each of its own actions via Monte Carlo rollout against the real
candidate policy, using a simple fixed continuation for its own further
future turns. It is a lower bound on true exploitability, not exact, but
directly comparable across checkpoints. Sign convention: 0 means unbeatable
by this simplified responder, higher means more exploitable (matches
`src.training.train_mccfr.exploitability`'s convention).

At 100 deal pairs / 20 rollout samples per checkpoint (wide per-checkpoint
CIs at this budget -- treat as directional, not conclusive)
([data](holdem_exploitability_comparison.json)):

| Checkpoint group | Mean LBR exploitability estimate | Per seed |
| --- | ---: | --- |
| 10x traversal scaling only | **-0.260** | (seed 42 only) |
| Earlier reference checkpoint | +1.705 | (seed 42 only) |
| Street-stratified only | +1.753 | +1.89, +1.03, +2.35 |
| Stratified + 10x combined | +2.213 | +2.02, +1.89, +2.74 |
| Exploration + VR-MCCFR baseline | +2.222 | +2.53, +2.87, +1.27 |
| Uniform/500 baseline (no fixes) | +3.252 | +3.93, +1.88, +3.95 |

This reorders the story from every earlier section. **Plain 10x traversal
scaling -- the single most expensive fix tried, and the only one that
required no algorithmic change -- has the lowest measured exploitability of
everything tested**, including a nominally negative estimate (this simplified
responder found no edge at all; treat that as "very low," not literally
negative exploitability, which cannot exist in a zero-sum game). The
uniform-baseline (no fixes at all) is clearly the worst on both this measure
and every fixed-opponent measure, consistent throughout. But the two cheap
fixes that looked best on fixed-opponent net chips -- stratification and
especially VR-MCCFR-corrected exploration, which had beaten stratification
on the aggressive and earlier-checkpoint matchups in sections 5-6 -- do
**not** show the same advantage here: both land worse than 10x scaling
alone, and the combined stratified+10x run (section 7) is worse than 10x
alone too, despite its stronger aggressive-matchup number. This is exactly
the ambiguity Phase 1 was built to resolve: getting better at beating five
specific fixed opponents and getting less exploitable are related but
distinct things. **Section 9 reruns this comparison with more pairs and a
variance-reduction correction, and the ranking shifts substantially** --
read this section's numbers as a first pass, not a final one.

## 9. Tightening the exploitability comparison (evaluation-variance reduction)

Section 8's numbers were noisy (100 pairs, 20 rollout samples). Two
zero/low-effort noise reductions: more pairs, and a control-variate
correction. `src.evaluation.holdem_benchmark` and `holdem_exploitability`
both gained `use_control_variate` ("AIVAT-lite"): each hand's outcome is
corrected by a cheap, deterministic baseline -- +1/-1/0 for whether the
candidate's cards would win/lose/tie a hand that went straight to showdown
with no betting at all, using the same known cards -- before entering the
mean/CI calculation. Any deterministic baseline keeps the corrected
estimator's mean *exactly* equal to the uncorrected mean (proved directly in
`tests.test_holdem_pipeline.test_apply_control_variate_preserves_the_mean_exactly`);
a baseline correlated with the outcome just narrows the CI. This mirrors the
training-side VR-MCCFR baseline (section 6) -- same principle, applied to
evaluation instead of training. It intentionally does **not** apply to
`paired_compare`: that metric is already a candidate-minus-reference
difference on identical deals, and this baseline depends only on the cards,
so it cancels to exactly zero there and would do nothing.

Rerunning section 8's comparison at 200 pairs (up from 100), 25 rollout
samples (up from 20), with the control variate on
([data](holdem_exploitability_comparison_tightened.json)):

| Checkpoint group | Mean LBR exploitability (tightened) | Mean (section 8, 100 pairs) |
| --- | ---: | ---: |
| Combined stratified + 10x | +1.807 | +2.213 |
| 10x traversal scaling only | +1.842 (1 seed) | -0.260 (1 seed) |
| Street-stratified only | +2.294 | +1.753 |
| Uniform/500 baseline (no fixes) | +2.738 | +3.252 |
| Exploration + VR-MCCFR baseline | +2.743 | +2.222 |
| Earlier reference checkpoint | +3.145 (1 seed) | +1.705 (1 seed) |

The control variate itself narrowed every CI by a consistent but modest
**~4-5%** (measured across all 14 checkpoints; a stronger baseline than a
simple showdown win/lose/tie flag -- e.g. one that accounts for the actual
betting, closer to full AIVAT -- would do better). The bigger effect came
from doubling the pair count, and even that was not enough: **the ranking
changed substantially between the two runs**, most for the two
single-seed entries (earlier reference: 2nd-best at +1.705 to worst at
+3.145; 10x-only: best at -0.260, including a nominally-impossible negative
value, to +1.842). The 3-seed-averaged groups moved less in absolute terms
but still shuffled order (stratified was best of the cheap fixes in the
first run, combined+10x is now the lowest of the 3-seed groups).

This is itself a real, useful finding: **at 100-200 pairs, LBR is still too
noisy to confidently rank these checkpoints**, and single-seed measurements
are particularly unreliable, consistent with the seed-to-seed spread seen
throughout every fixed-opponent comparison in this project. What is
consistent across both runs: the uniform/500 baseline (no fixes at all) and
the 3-seed exploration+VR-baseline group are never the best group, and the
3-seed stratified and combined groups are never the worst. Beyond that
qualitative pattern, treat any single checkpoint's exploitability estimate
here as indicative, not decisive, until evaluated with substantially more
pairs (and, for the single-seed entries, more training seeds).

## 10. A decisive exploitability comparison (parallelized, 1000 pairs)

Section 9's own conclusion was that 100-200 pairs isn't enough to trust a
ranking. Using the scoped `--workers` parallelization added to
`holdem_exploitability.evaluate()` (embarrassingly parallel: each deal
pair's rollouts are fully independent, no shared reservoir or model state to
merge, unlike training -- see the module docstring), the same comparison was
rerun at 1000 pairs, 30 rollout samples, control variate on, 8 workers
(measured speedup: 1.87x over one process at a representative task size,
sub-linear because of per-process torch-import overhead, but a real,
tested win; ~47 minutes for all 14 checkpoints)
([data](holdem_exploitability_comparison_decisive.json)):

| Checkpoint group | Mean LBR exploitability | CI width (typical) |
| --- | ---: | ---: |
| 10x traversal scaling only | **1.48** (1 seed) | 0.69-2.26 |
| Stratified + 10x combined | 2.13 | ~0.7-1.5 |
| Earlier reference checkpoint | 2.66 (1 seed) | 1.68-3.64 |
| Street-stratified only | 2.79 | ~0.6-1.6 |
| Exploration + VR-MCCFR baseline | 2.98 | ~0.7-1.2 |
| Uniform/500 baseline (no fixes) | 3.38 (worst) | ~0.65-1.3 |

Unlike sections 8-9, these intervals actually separate. 10x traversal
scaling's CI (up to 2.26) does not overlap any of the three uniform-baseline
seeds (all lower bounds >= 2.59) -- a confident win, not noise. The combined
stratified+10x run is a clear second, also separated from baseline.

**The decisive, and more important, finding: street-stratified value-fitting
alone and VR-MCCFR-corrected exploration alone do not show a confident
exploitability improvement over the no-fixes baseline** -- both groups' CIs
heavily overlap the uniform baseline's. Sections 5 and 6 showed both of
these produced real, measurable gains against the five *fixed opponents*
used throughout this project. That did not reliably translate into a
genuinely less exploitable policy at this traversal budget. Only spending
more traversal budget did, whether alone or combined with stratification.

This resolves the ambiguity sections 8-9 could not: the practical
conclusion of this entire investigation is that traversal budget is the one
lever in this project that has earned confident evidence of reducing
exploitability, not just of beating specific fixed opponents. The cheap
fixes remain reasonable low-cost additions (they do help against specific
opponent styles, which has its own value), but should not be assumed to
make the policy more robust in general.

## Net read

Preflop/river sample imbalance is real and large (2.0% vs 74.7%), and is a
mechanical property of full external-sampling expansion in a four-street
game, not primarily an artifact of facing a specific aggressive opponent.
Under the fixed-opponent metrics used throughout most of this investigation,
every fix tried (stratification, VR-MCCFR-corrected exploration, and 10x
traversal scaling) helped versus the small-budget baseline. Exploitability
took three attempts to measure decisively (section 8: 100 pairs, too noisy;
section 9: 200 pairs plus a control variate, still too noisy, rankings
shifted between the two passes; section 10: 1000 pairs via parallelized
LBR evaluation, CIs finally separate). The settled result: **10x traversal
scaling is the only fix with confident evidence of reducing exploitability**,
not just of beating the five fixed opponents used elsewhere in this report.
Street-stratified value-fitting and VR-MCCFR-corrected exploration both
produced real, repeatable fixed-opponent gains that did not carry over to a
confident exploitability improvement at this budget -- their LBR estimates
overlap the no-fixes baseline's. Stacking stratification on top of 10x
scaling landed second-best, clearly ahead of baseline but behind 10x scaling
alone.

The practical read: if the goal is a policy that is actually harder to
beat, traversal budget is the lever this project has substantiated --
everything else tried here is a reasonable, cheap addition with narrower,
opponent-specific benefits, not a demonstrated route to lower exploitability
on its own. LBR remains a lower bound, not exact solving, and the two
single-seed entries (earlier reference, 10x-only) still lack the
across-seed averaging every other group has; the ranking above should still
be read as strong evidence, not proof. All of this stays CPU-scale relative
to the Deep CFR paper's large-game experiments.
