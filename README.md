[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/arrafi97/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/arrafi97/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A forecaster that reads one snapshot of Roblox game records and ranks
the games under 25,000 total visits most likely to pass 100,000 visits
within the next 30 days.

## Method

A game breaks out when its visits at the snapshot plus its visits over
the next 30 days reach 100,000, so the program projects each eligible
game's next 30 days and ranks by the projected total:

- **Steady games** (7+ days of history): a log-linear fit of daily
  visits over the last 7 days gives the current level (the fit's
  endpoint) and the recent growth rate, blended with the 14-day slope.
  Growth is shrunk — sustained growth runs at roughly half the fitted
  slope — and capped, and discounted when the log-linear fit is noisy:
  a noisy fit means the rise is a one-day spike that fades, not steady
  growth. The projection compounds the level at that growth rate for
  30 days.
- **New launches** (6 or fewer nonzero days): the level is the mean of
  the last two nonzero days and growth is the slope over the nonzero
  days, shrunk hard — a few points of history say little. Launches are
  trusted only when their staying power looks real (a good favourites
  share or long sessions); a launch with neither is discounted steeply.
- **Quality**: favourites share and average session length lift the
  projection slightly, since staying power shows there.

The week itself is classified from the platform-wide drift — the
median log-slope of daily visits across every game in the snapshot,
averaged with the same median over the established games. In a viral
week the platform drifts up and many games break out, so up to 10
picks are listed; in a normal week 6; in a quiet week 2, since a short
list keeps the score's denominator small when only a couple of games
break out; in a week where the platform drifts down hard, nothing
breaks out, so the answer is the empty list. Only games whose projected
total reaches 100,000 visits are listed.

The program is deterministic (pure arithmetic, no randomness, ties
broken by game id) and uses only the Python standard library.

## How to run

```sh
python3 main.py
```

It reads every `<id>.in` snapshot from `/input` (or `$MAKEFUN_INPUT_DIR`)
and writes `<id>.out` with `{"ranked": [...]}` to `/output` (or
`$MAKEFUN_OUTPUT_DIR`). Each case runs in well under a second.

## Local check

On the public examples it passes 13/13 with the kit's checker:

```sh
python3 main.py  # with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR set
node examples/reference/checker/pack/main.ts \
  examples/input/<id>.in examples/reference/<id>.out /output/<id>.out
```
