# Heads-up preflop charts at 100 BB

Start with [01 · Button first to act](charts/01_button_open.png). If the button limps, go to [02 · Big blind vs. limp](charts/02_bb_vs_limp.png), then [09 · BTN vs. isolation raise](charts/09_btn_vs_iso3.png) if the big blind raises. If the button shoves, use [15 · Big blind vs. opening shove](charts/15_bb_vs_open_jam.png).

These are **original study ranges** for two players with 200 chips each, 1/2 blinds, no ante and no rake. The button posts the small blind. The project uses a 3 BB opening raise. Raise amounts are totals for the street. A raise to 3 BB means 6 chips total.

Each grid covers all 169 starting hands. Read a mixed cell from left to right in the order of its colored stripes. A gray cell means your earlier actions have zero frequency for that hand. Each percentage in the legend weights actual hand combinations and your prior actions.

The non-all-in mixes and the decisions to shove are hand-designed. Calls facing all-ins use simulated showdown equity against a specified opponent range. See [assumptions and sources](method.md) before using them as training targets.

[Action frequencies (CSV)](actions.csv) · [Shove assumptions (CSV)](shove_ranges.csv)

## Opening and main line

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [01 · Button first to act](charts/01_button_open.png) | SB posts 0.5 → BB posts 1 | Fold / Limp / Raise to 3 BB |
| [02 · Big blind vs. limp](charts/02_bb_vs_limp.png) | BTN calls to 1 → BB acts | Check / Raise to 3 BB |
| [03 · Big blind vs. a 3 BB open](charts/03_bb_vs_open_3.png) | BTN raises to 3 → BB acts | Fold / Call / Raise to 9 BB |
| [04 · BTN vs. 9 BB 3-bet](charts/04_open3_vs_9.png) | BTN to 3 → BB raises to 9 | Fold / Call / Raise to 27 BB |
| [05 · BB vs. 27 BB 4-bet](charts/05_open3_vs_27.png) | BTN to 3 → BB to 9 → BTN to 27 | Fold / Call / All-in |
| [06 · BTN vs. a 100 BB 5-bet shove](charts/06_open3_vs_jam.png) | BTN to 3 → BB to 9 → BTN to 27 → BB jams | Fold / Call |
| [07 · BB vs. a direct 4-bet shove](charts/07_open3_vs_4bet_jam.png) | BTN to 3 → BB to 9 → BTN jams | Fold / Call |
| [08 · BTN vs. a shove over 3 BB](charts/08_open3_vs_direct_jam.png) | BTN to 3 → BB jams | Fold / Call |

## Limp line

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [09 · BTN vs. a 3 BB isolation raise](charts/09_btn_vs_iso3.png) | BTN limps → BB raises to 3 | Fold / Call / Raise to 9 BB |
| [10 · BB vs. 9 BB re-raise](charts/10_limp_vs_9.png) | BTN limps → BB to 3 → BTN raises to 9 | Fold / Call / Raise to 27 BB |
| [11 · BTN vs. 27 BB 4-bet](charts/11_limp_vs_27.png) | BTN limps → BB to 3 → BTN to 9 → BB to 27 | Fold / Call / All-in |
| [12 · BB vs. a 100 BB 5-bet shove](charts/12_limp_vs_jam.png) | BTN limps → BB to 3 → BTN to 9 → BB to 27 → BTN jams | Fold / Call |
| [13 · BTN vs. a direct 4-bet shove](charts/13_limp_vs_4bet_jam.png) | BTN limps → BB to 3 → BTN to 9 → BB jams | Fold / Call |
| [14 · BB vs. a shove over 3 BB](charts/14_limp_vs_direct_jam.png) | BTN limps → BB to 3 → BTN jams | Fold / Call |

## Immediate jams

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [15 · Big blind vs. an opening shove](charts/15_bb_vs_open_jam.png) | BTN pushes 100 into the blinds | Fold / Call |
| [16 · Button vs. a shove over a limp](charts/16_limp_vs_jam.png) | BTN limps → BB pushes 100 | Fold / Call |

## Versus a 2 BB open

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [17 · Big blind vs. a 2 BB open](charts/17_bb_vs_open2.png) | BTN raises to 2 → BB acts | Fold / Call / Raise to 6 BB |
| [18 · BTN vs. 6 BB 3-bet](charts/18_open2_vs_6.png) | BTN to 2 → BB raises to 6 | Fold / Call / Raise to 18 BB |
| [19 · BB vs. 18 BB 4-bet](charts/19_open2_vs_18.png) | BTN to 2 → BB to 6 → BTN to 18 | Fold / Call / All-in |
| [20 · BTN vs. a 100 BB 5-bet shove](charts/20_open2_vs_jam.png) | BTN to 2 → BB to 6 → BTN to 18 → BB jams | Fold / Call |
| [21 · BB vs. a direct 4-bet shove](charts/21_open2_vs_4bet_jam.png) | BTN to 2 → BB to 6 → BTN jams | Fold / Call |
| [22 · BTN vs. a shove over 2 BB](charts/22_open2_vs_direct_jam.png) | BTN to 2 → BB jams | Fold / Call |

## Versus a 2.5 BB open

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [23 · Big blind vs. a 2.5 BB open](charts/23_bb_vs_open2_5.png) | BTN raises to 2.5 → BB acts | Fold / Call / Raise to 7.5 BB |
| [24 · BTN vs. 7.5 BB 3-bet](charts/24_open2_5_vs_7.5.png) | BTN to 2.5 → BB raises to 7.5 | Fold / Call / Raise to 22.5 BB |
| [25 · BB vs. 22.5 BB 4-bet](charts/25_open2_5_vs_22.5.png) | BTN to 2.5 → BB to 7.5 → BTN to 22.5 | Fold / Call / All-in |
| [26 · BTN vs. a 100 BB 5-bet shove](charts/26_open2_5_vs_jam.png) | BTN to 2.5 → BB to 7.5 → BTN to 22.5 → BB jams | Fold / Call |
| [27 · BB vs. a direct 4-bet shove](charts/27_open2_5_vs_4bet_jam.png) | BTN to 2.5 → BB to 7.5 → BTN jams | Fold / Call |
| [28 · BTN vs. a shove over 2.5 BB](charts/28_open2_5_vs_direct_jam.png) | BTN to 2.5 → BB jams | Fold / Call |

## Limp then a 2 BB raise

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [29 · BTN vs. a 2 BB isolation raise](charts/29_btn_vs_iso2.png) | BTN limps → BB raises to 2 | Fold / Call / Raise to 6 BB |
| [30 · BB vs. 6 BB re-raise](charts/30_limp2_vs_6.png) | BTN limps → BB to 2 → BTN raises to 6 | Fold / Call / Raise to 18 BB |
| [31 · BTN vs. 18 BB 4-bet](charts/31_limp2_vs_18.png) | BTN limps → BB to 2 → BTN to 6 → BB to 18 | Fold / Call / All-in |
| [32 · BB vs. a 100 BB 5-bet shove](charts/32_limp2_vs_jam.png) | BTN limps → BB to 2 → BTN to 6 → BB to 18 → BTN jams | Fold / Call |
| [33 · BTN vs. a direct 4-bet shove](charts/33_limp2_vs_4bet_jam.png) | BTN limps → BB to 2 → BTN to 6 → BB jams | Fold / Call |
| [34 · BB vs. a shove over 2 BB](charts/34_limp2_vs_direct_jam.png) | BTN limps → BB to 2 → BTN jams | Fold / Call |

## Limp then a 3.5 BB raise

| Chart | Earlier actions in BB | Options |
| --- | --- | --- |
| [35 · BTN vs. a 3.5 BB isolation raise](charts/35_btn_vs_iso3_5.png) | BTN limps → BB raises to 3.5 | Fold / Call / Raise to 10.5 BB |
| [36 · BB vs. 10.5 BB re-raise](charts/36_limp3_5_vs_10.5.png) | BTN limps → BB to 3.5 → BTN raises to 10.5 | Fold / Call / Raise to 31.5 BB |
| [37 · BTN vs. 31.5 BB 4-bet](charts/37_limp3_5_vs_31.5.png) | BTN limps → BB to 3.5 → BTN to 10.5 → BB to 31.5 | Fold / Call / All-in |
| [38 · BB vs. a 100 BB 5-bet shove](charts/38_limp3_5_vs_jam.png) | BTN limps → BB to 3.5 → BTN to 10.5 → BB to 31.5 → BTN jams | Fold / Call |
| [39 · BTN vs. a direct 4-bet shove](charts/39_limp3_5_vs_4bet_jam.png) | BTN limps → BB to 3.5 → BTN to 10.5 → BB jams | Fold / Call |
| [40 · BB vs. a shove over 3.5 BB](charts/40_limp3_5_vs_direct_jam.png) | BTN limps → BB to 3.5 → BTN jams | Fold / Call |
