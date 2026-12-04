# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/arrafi97/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/arrafi97/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, 15 paid places). The program reads one snapshot of Roblox game
records and ranks the games under 25,000 visits most likely to pass 100,000
visits within the next 30 days.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # local run with explicit paths
```

Python 3.13, standard library only. Deterministic (fixed tie-break by game
id), offline, ~0.1 s per snapshot, well inside the 2 s cap.

## Method

A logistic model fitted on the 12 public practice snapshots
(leave-one-case-out NDCG total 7.45/12; 10 of 12 cases at or above the 0.4
bar; the three no-breakout weeks all answered with an empty list):

- **Sustained growth, not spikes.** Each game's daily visits are fitted
  log-linearly. Games whose last 3 days sit far above or below their own
  trend line (|residual| > 0.35) are never picked: in all 12 practice
  snapshots, not one breakout had such a residual — those are one-day
  spikes that fade.
- **Level sweet spot.** The fitted daily level matters most around
  700–2,000 visits/day: high enough to reach 100k, low enough to still be
  early.
- **Staying power.** Favorites share (best around 5–12%) and session
  length (best around 13–25 min) predict whether growth turns into a
  breakout.
- **Young games.** Slopes fitted from fewer than 5 observed days are
  shrunk toward zero; a one-day-old game is judged on its first-day level,
  favorites, and session instead.
- **Week kind.** When the platform's daily visits shrink on both the
  established games and the whole snapshot, the answer is an empty list —
  in a no-breakout week any pick scores 0, while an empty list scores 1.

Picks are every eligible game with breakout probability ≥ 0.18, most
confident first, at most 10. If no game clears the bar on a week that does
not look like a no-breakout week, the single best guess is returned
instead of an empty list.

## Files

- `main.py` — the whole program (features, fitted weights, selection).
- `README.md` — this file.
- `LICENSE` — MIT.

## License

MIT. See [LICENSE](LICENSE).
