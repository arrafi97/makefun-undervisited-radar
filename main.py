#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in (or
$MAKEFUN_INPUT_DIR) and writes a ranked list of at most 10 eligible
game ids to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).

Method
------
A game breaks out when its visits at the snapshot plus its visits over
the next 30 days reach 100,000, so the program projects each eligible
game's next 30 days and ranks by the projected total:

* Steady games (7+ days of history): a log-linear fit of daily visits
  over the last 7 days gives the current level (the fit's endpoint) and
  the recent growth rate, blended with the 14-day slope.  Growth is
  shrunk (sustained growth runs at roughly half the 14-day slope) and
  capped, and discounted when the log-linear fit is noisy -- a noisy
  fit means the rise is a one-day spike that fades, not steady growth.
  The projection compounds the level at that growth rate for 30 days.
* New launches (6 or fewer nonzero days): the level is the mean of the
  last two nonzero days and growth is the slope over the nonzero days,
  shrunk hard -- two points of history say little.  Launches are
  boosted only when their staying power looks real (a good favourites
  share or long sessions); a launch with neither is discounted steeply.
* Quality: favourites share and average session length lift the
  projection slightly, since staying power shows there.

The week itself is classified from the platform-wide drift -- the
median log-slope of daily visits across every game in the snapshot,
averaged with the same median over the established games.  In a viral
week the platform drifts up and many games break out, so up to 10
picks are listed; in a normal week 6; in a quiet week 2, since a short
list keeps the score's denominator small when only a couple of games
break out; in a week where the platform drifts down hard, nothing
breaks out, so the answer is the empty list.  Only games whose
projected total reaches 100,000 visits are listed.

Deterministic: pure arithmetic, no randomness, ties broken by game id.
Standard library only.
"""

import json
import math
import os
import statistics

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
FORECAST_DAYS = 30

# Growth shrinkage: sustained growth runs at about half the fitted slope.
W_SLOPE_14 = 0.5
W_SLOPE_7 = 0.5
GROWTH_CAP = 0.15
# A noisy log-linear fit (spike, not steady growth) discounts growth.
NOISE_WEIGHT = 2.0
NOISE_FLOOR = 0.3
# Launch branch: growth over nonzero days is shrunk hard.
LAUNCH_GROWTH_SHRINK = 0.3
LAUNCH_GROWTH_CAP = 0.10
LAUNCH_LOW_QUALITY = 0.2
# Quality lifts.
FAVOURITE_WEIGHT = 1.0
SESSION_WEIGHT = 0.3
# Week classification: median log-slope of daily visits, averaged over
# all games and over the established games (25,000+ visits).  The two
# medians estimate the same platform-wide drift from different game
# subsets, so averaging them makes the call steadier near a boundary.
NONE_BELOW = -0.011
QUIET_BELOW = 0.0
NORMAL_BELOW = 0.018
MAX_PICKS = {"none": 0, "quiet": 2, "normal": 6, "viral": 10}


def fit_log(values):
    """Log-linear fit of values against day index.

    Returns (intercept, slope, residual_std) of log(value + 1).
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    xs = list(range(n))
    ys = [math.log(v + 1) for v in values]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return mean_y, 0.0, 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    intercept = mean_y - slope * mean_x
    resid = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    sigma = math.sqrt(sum(r * r for r in resid) / n)
    return intercept, slope, sigma


def project(level, growth, days=FORECAST_DAYS):
    """Sum of daily visits over `days` days, compounding at `growth`."""
    total = 0.0
    current = level
    for _ in range(days):
        total += current
        current *= 1.0 + growth
    return total


def quality_multiplier(fav_ratio, session_min):
    return (1.0 + FAVOURITE_WEIGHT * min(fav_ratio, 0.15)
            + SESSION_WEIGHT * min(session_min, 30.0) / 30.0)


def projected_total(game):
    """Projected visits 30 days after the snapshot for one game."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    fav_ratio = game.get("favorites", 0) / max(1, visits)
    session_min = game.get("avg_session_min", 10.0)
    nonzero = [v for v in daily if v > 0]
    count_nonzero = len(nonzero)

    if count_nonzero <= 6:
        # New launch: little history, so trust the level but shrink the
        # growth hard, and demand evidence of staying power.
        if nonzero:
            level = sum(nonzero[-2:]) / len(nonzero[-2:])
        else:
            level = 0.0
        if len(nonzero) >= 2:
            _, slope_nz, _ = fit_log(nonzero)
        else:
            slope_nz = 0.0
        growth = max(0.0, min(LAUNCH_GROWTH_CAP,
                              LAUNCH_GROWTH_SHRINK * slope_nz))
        mult = quality_multiplier(fav_ratio, session_min)
        if fav_ratio < 0.06 and session_min < 14:
            mult *= LAUNCH_LOW_QUALITY
        # A launch that has already sustained more days is more reliable.
        mult *= 0.7 + 0.1 * count_nonzero
        return (visits + project(level, growth)) * mult

    # Steady game: level from the last-7-days fit, growth blended from
    # the 14-day and 7-day slopes, discounted when the fit is noisy.
    _, slope_14, sigma = fit_log(daily)
    intercept_7, slope_7, _ = fit_log(daily[-7:])
    level = math.exp(intercept_7 + slope_7 * 6) - 1.0
    if level < 0:
        level = 0.0
    growth = W_SLOPE_14 * slope_14 + W_SLOPE_7 * slope_7
    growth = max(0.0, min(GROWTH_CAP, growth))
    growth *= math.exp(-NOISE_WEIGHT * max(0.0, sigma - NOISE_FLOOR))
    mult = quality_multiplier(fav_ratio, session_min)
    return (visits + project(level, growth)) * mult


def week_kind(games):
    """Classify the week from the platform-wide drift of daily visits.

    The drift is the median log-slope across games, averaged over all
    games and over the established games (25,000+ visits), which carry
    the platform trend without breakout noise.
    """
    slopes = []
    established = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) >= 7:
            _, slope, _ = fit_log(daily)
            slopes.append(slope)
            if game.get("visits", 0) >= ELIGIBLE_VISITS:
                established.append(slope)
    if len(slopes) < 20:
        # Too few games to judge the platform (e.g. the tiny example):
        # rank normally and let the projection gate decide.
        return "viral"
    median_slope = statistics.median(slopes)
    if len(established) >= 20:
        median_slope = (median_slope
                        + statistics.median(established)) / 2.0
    if median_slope < NONE_BELOW:
        return "none"
    if median_slope < QUIET_BELOW:
        return "quiet"
    if median_slope < NORMAL_BELOW:
        return "normal"
    return "viral"


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    kind = week_kind(games)
    max_picks = MAX_PICKS[kind]
    if max_picks == 0:
        return []
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        total = projected_total(game)
        if total >= BREAKOUT_VISITS:
            scored.append((-total, game["id"]))
    scored.sort()
    return [gid for _, gid in scored[:max_picks]]


def main():
    in_files = sorted(
        name for name in os.listdir(INPUT_DIR) if name.endswith(".in"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in in_files:
        case_id = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r",
                  encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
