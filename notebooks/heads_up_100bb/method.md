# How to use the 100 BB baseline

[Chart index](README.md) · [Actions](actions.csv) · [Opponent ranges](shove_ranges.csv) · [Calculation code](source/build.py)

## Which charts to trust for which question

**Version 1 is a proposed starting policy for the simulator.** The opening, raising, checking, limping, non-all-in calling and folding frequencies are authored estimates. The hand groups and percentage overrides are explicit in the generator. The model for calling an all-in uses the pot odds and a simulated equity calculation. The full tree has no measured equilibrium guarantee.

Use these published **heads-up, 100 BB** solver charts to review the same decisions. The [SolvePoker setup](https://solvepoker.app/nlhe-preflop-charts) includes a 5% rake capped at 2 BB, a 2.5 BB open, a 10 BB 3-bet and a 3.5 BB isolation raise. Those settings affect which hands can profitably continue. Our game takes no rake. Its default opening size here is 3 BB. The links below go directly to the published grids so the original frequencies can be inspected separately.

| Decision | Raised pot | Limped pot |
| --- | --- | --- |
| Button first | [Open, complete or fold](https://solvepoker.app/solver/nlhe/hu-100bb/ip-open) | Same opening decision |
| BB responds | [Facing an open](https://solvepoker.app/solver/nlhe/hu-100bb/oop-vs-ip-open) | [Facing a limp](https://solvepoker.app/solver/nlhe/hu-100bb/oop-vs-ip-limp) |
| Button responds | [Facing a 3-bet](https://solvepoker.app/solver/nlhe/hu-100bb/ip-vs-oop-3bet) | [Facing an isolation raise](https://solvepoker.app/solver/nlhe/hu-100bb/ip-vs-oop-limp-raise) |
| BB acts again | [Facing a 4-bet](https://solvepoker.app/solver/nlhe/hu-100bb/oop-vs-ip-4bet) | [Facing a limp-reraise](https://solvepoker.app/solver/nlhe/hu-100bb/oop-vs-ip-limp-3bet) |
| Button acts again | [Facing a 5-bet](https://solvepoker.app/solver/nlhe/hu-100bb/ip-vs-oop-5bet) | [Facing a 4-bet](https://solvepoker.app/solver/nlhe/hu-100bb/ip-vs-oop-limp-4bet) |
| BB faces final shove | — | [Facing a 5-bet](https://solvepoker.app/solver/nlhe/hu-100bb/oop-vs-ip-limp-5bet) |

I used two broad frequency checks when choosing the starting bands. SolvePoker's [button](https://solvepoker.app/solver/nlhe/hu-100bb/ip-open) raises about 69% and limps about 17%. Its [big blind](https://solvepoker.app/solver/nlhe/hu-100bb/oop-vs-ip-limp) raises about 42% against a limp. Our corresponding rates are 68.8%, 16.9% and 40.9%. Similar totals can hide substantially different decisions with individual hands. The local charts do not copy the published hand-by-hand strategies.

## Which sequence applies?

**One BB is two chips.** All amounts include chips already posted on this street. On the button you pay one more chip to limp, or five more to raise to 3 BB. The big blind can check after a limp. A normal call to match a raise ends preflop.

- **Default line:** Button raises to 3 BB, big blind can raise to 9, button can raise to 27, big blind can shove to 100. Chart 06 decides the final call. Charts 07 and 08 handle earlier shoves in that same line.
- **Limp line:** Button completes to 1 BB. Chart 02 lets the big blind check or raise to 3 BB. Chart 09 covers the button's reply, then chart 10 covers the big blind's next decision. Charts 13 and 14 handle earlier shoves in that line.
- **Alternate sizes:** Charts 17–28 cover 2 and 2.5 BB opens. They assume the same opening hand mix as chart 01 when replaying those alternate sizes. Charts 29–40 handle an opponent raising a limp to 2 or 3.5 BB. Charts 29 and 35 give the button's reply. The later charts use the same initial isolation range as chart 02. The 3.5 BB response is for a human-entered size that the bot itself does not choose.
- **Unlisted amounts:** There is no chart for every whole-chip raise. Match the complete action sequence. A future chart lookup should return “uncovered” on an unknown sequence or inactive hand and let the learned policy handle it. Never silently interpret a missing row as fold.

The continuation lines use pot-sized reraises. The 2.5 and 3.5 BB inputs are legal human amounts outside the opening presets. The recommended raises in the charts are available to the bot. The charts omit other legal branches, including smaller reraises. For an example of how bet-size choices shape the tree, see [OpenSolver's heads-up preflop description](https://github.com/weston/OpenSolver#preflop-solves).

## Reading the data

Use `history_bb` and `hand` as the lookup key. An empty history is the button's first decision. `limp raise:3 raise:9` means the button completed, the big blind raised to 3 BB, then the button reraised to 9 BB. The first actor is always the button. A final `raise:100` is a shove. `actor` is the player deciding now. Each of the 40 positions has one row per starting-hand class.

- `AA` means a pair, `AKs` means suited, and `AKo` means offsuit. The grid puts suited hands above the diagonal and offsuit below.
- `reach_pct` measures how often the acting seat took its own earlier actions with this hand under the baseline. It excludes opponent reach. A zero means the spot is outside the baseline for that hand. All action columns then equal zero.
- For an active row, the four percentages sum to 100. Sample from them directly. The small blind's first call is a limp. `raise_to_bb` is the total in BB, including any blind or previous bet. A value of 100 means all-in.
- For example, the opening row for AA raises 95% and limps 5%. A later chart reached by limping shows what to do when that 5% event has already happened. Do not multiply the decision probability by 5% again.
- Legend totals weight six combinations per pair, four per suited class and twelve per offsuit class, multiplied by the acting player's earlier action frequencies. They describe that player's range before correcting for the opponent's card blockers. The all-in equity calculation handles blockers separately.

## Why an all-in call depends on the line

If both players began with 100 BB and the opponent shoves, the final pot after a call is 200 BB. With no rake or other players, the required equity is **(100 − your current contribution in BB) / 200**. The blind facing an open shove needs 99/200, or 49.5%. After raising to 27 BB, the caller needs only 73/200, or 36.5%.

Chart 15 assumes a specific model for an opening shove. It gives 100% weight to 66+, A8s+, ATo+, KQs and KJs, and 50% weight to 22–55, A2s–A7s, A9o, KQo and QJs. Here, 66+ includes every higher pair, and A8s+ includes suited aces down to an eight. Under this model, AA has about 84.7% equity and 72o has about 25.7%. That produces a call with AA and a fold with 72o. The 5.9% overall call rate only applies to this assumed shove range.

[Shove ranges](shove_ranges.csv) lists every modeled opponent hand and its relative weight. There are separate assumptions for an immediate shove, a shove over an initial raise, and a shove over a reraise. A final shove following the ordinary raise sequence instead uses the preceding charts' actual raise weights multiplied together. Out-of-sequence shoves are opponent scenarios. They do not prescribe a first-action shove by the bot.

For each hero hand, the calculation removes blocked opponent combinations and weights the remaining ones by the listed range. [Matchup data](source/equity.csv) gives estimated heads-up wins plus half of ties. [The simulator](source/equity.cpp) sampled 20,000 legal boards and opposing suit assignments per distinct unordered hand-class matchup, with a fixed seed per pair. Same-class equity is 50% by symmetry. Borderline estimates can switch with sampling noise or a different opponent. Review hands near the threshold before freezing the policy.

## Rebuild and verify

From the repository root with the existing Windows virtual environment and Pillow installed:

```powershell
.\.venv\Scripts\python.exe -B notebooks/heads_up_100bb/source/build.py
```

The script loads the included matchup data, checks the grids against [NoLimitHoldem](../../src/env/holdem_nl.py) with both button assignments, checks that every gray mask equals the product of the acting player's own earlier charted choices, and writes the PNGs, CSV files and chart index. It uses Segoe UI or DejaVu Sans. To regenerate the underlying equity data with GNU C++17, compile `source/equity.cpp` with optimization and capture its standard output as ASCII in `source/equity.csv`. The charts can be rebuilt without compiling C++.

The model uses two equal stacks, no antes, no rake and no tournament payouts. Six-max and nine-max strategies require separate charts. Changing effective stacks or rake also requires recalibration.
