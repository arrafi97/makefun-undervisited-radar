#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out: at most 10 eligible games
(visits < 25,000) most likely to pass 100,000 visits within the next 30 days,
most confident first. An empty list is a deliberate answer when the week
looks like a no-breakout week.

Method (fitted on the 12 public practice snapshots, leave-one-case-out
NDCG total 7.45/12, 10 of 12 cases at or above the 0.4 bar):
a logistic model over per-game trend features. The strongest signals are
sustained log-linear growth (not a one-day spike: games whose last 3 days
sit far above or below their own trend line never broke out in practice),
a fitted daily level in the 700-2,000 sweet spot, favorites share, session
length, and release age; slopes from fewer than 5 observed days are shrunk
toward zero. A week-level rule returns an empty list when the platform
drift is negative on both the established games and the whole snapshot.

Pure standard library, deterministic (fixed tie-break by game id), no
network, no randomness, no file reads besides the one snapshot.
"""

import json
import math
import os
import sys

# --- fitted logistic model (trained on the 12 public practice snapshots) ---
# Feature order:
#   loglvl, loglvl2, slope, slope_t, slope7, slope7_t, slope_adj, resid,
#   absresid, fav, fav2, sess, sess2, logage, age_mid, npts, logm3,
#   lvl_over_need, pdrift, curv, abs_curv, lvl_mid, curv_pos
INTERCEPT = -5.17857511037637
WEIGHTS = [
    0.4995346400871035, -0.2158299960089485, 0.13356557374580702,
    0.4808954383216391, -0.039821339481457683, 0.20542866062330667,
    -0.03818835626129112, 0.10964610776479893, -0.41797001599717054,
    0.46023716529009284, -0.25091771448393024, 0.2843735770544283,
    -0.25639374046218305, -0.1545987988335865, 0.2061744732877418,
    0.02929323602994398, 0.1596285190461572, 0.030386203657182937,
    0.599393105309606, -0.15735020105542544, -0.3110322396540793,
    0.45505932108346087, -0.3375959701188933,
]
MEANS = [
    4.695468565344089, 7.804206739418578, 0.017962054321089042,
    0.01713815127289644, 0.02305910928790455, 0.022235206239711956,
    0.008168694525960855, 0.0043858588245911595, 0.09628910667898401,
    0.052467210006016916, 0.00119824063724439, 13.879956989247326,
    0.7588270537634401, 3.5727746340272803, 0.4021505376344086,
    11.931612903225806, 4.68177183660289, 0.09364324754999974,
    0.008035918376833314, 0.000749154909583794, 0.005428750285034227,
    0.12344086021505377, 0.07096774193548387,
]
STDS = [
    1.5790318572154658, 8.764011491591965, 0.0816750984189401,
    0.07886636403894418, 0.11183519866281542, 0.10983893796454455,
    0.08133186823952979, 0.20442513620228317, 0.1803809302667946,
    0.029846974926636672, 0.0013547840977886864, 7.675151527226806,
    0.8032242242492329, 1.5817431155028097, 0.49033201273705396,
    4.0277599340967605, 1.58916289108206, 0.12913904818454255,
    0.018642826381060792, 0.010471578403019738, 0.008985758603027482,
    0.3289425698270517, 0.2567709515113864,
]

# --- decision constants (tuned by leave-one-case-out on the practice set) ---
PICK_THRESHOLD = 0.18   # pick every eligible game with p >= this, at most 10
MAX_PICKS = 10
RESID_GATE = 0.35       # |last-3-days residual vs own trend| above this: never pick
EMPTY_DRIFT_ALL = 0.010  # no-breakout week when drift_all below this ...
EMPTY_DRIFT_EST = -0.005  # ... and established-games drift below this


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def loglin(xs, ys):
    """Least-squares fit of y = a + b*x; returns (slope b, intercept a)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0, my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return b, my - b * mx


def solve3(mat, vec):
    """Solve a 3x3 linear system by Gaussian elimination (partial pivoting)."""
    a = [row[:] + [vec[i]] for i, row in enumerate(mat)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return (0.0, 0.0, 0.0)
        a[col], a[piv] = a[piv], a[col]
        for r in range(col + 1, 3):
            f = a[r][col] / a[col][col]
            for c in range(col, 4):
                a[r][c] -= f * a[col][c]
    out = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        s = a[i][3] - sum(a[i][j] * out[j] for j in range(i + 1, 3))
        out[i] = s / a[i][i]
    return (out[0], out[1], out[2])


def quad_curv(xs, ys):
    """Leading coefficient of the quadratic fit y ~ c2*x^2 + c1*x + c0."""
    n = len(xs)
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x ** 3 for x in xs)
    s4 = sum(x ** 4 for x in xs)
    t0 = sum(ys)
    t1 = sum(x * y for x, y in zip(xs, ys))
    t2 = sum(x * x * y for x, y in zip(xs, ys))
    c2, _, _ = solve3(
        [[s4, s3, s2], [s3, s2, s1], [s2, s1, float(n)]],
        [t2, t1, t0],
    )
    return c2


def platform_drift(games):
    """Log-linear slope of the total daily visits of the given games."""
    if not games:
        return 0.0
    n = len(games[0]["daily_visits"])
    totals = [0.0] * n
    for g in games:
        d = g["daily_visits"]
        for i in range(min(n, len(d))):
            totals[i] += d[i]
    b, _ = loglin(list(range(n)), [math.log(max(t, 1.0)) for t in totals])
    return b


def game_features(g, drift_est):
    """The 23 model features for one game, in WEIGHTS order."""
    d = g.get("daily_visits") or []
    n = len(d)
    visits = g.get("visits") or 0
    age = g.get("days_since_release") or 1
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) >= 3:
        b, a = loglin([p[0] for p in pts], [p[1] for p in pts])
        lvl = math.exp(a + b * (n - 1))
        resid = sum(
            math.log(max(v, 1)) - (a + b * i)
            for i, v in enumerate(d[-3:], start=n - 3)
        ) / 3.0
        npts = len(pts)
    elif pts:
        b, lvl, resid, npts = 0.0, float(max(d)), 0.0, len(pts)
    else:
        b, lvl, resid, npts = 0.0, 0.0, 0.0, 0
    pts7 = [(i, math.log(v)) for i, v in enumerate(d[-7:], start=max(0, n - 7)) if v > 0]
    b7 = loglin([p[0] for p in pts7], [p[1] for p in pts7])[0] if len(pts7) >= 3 else b
    if len(pts) >= 6:
        curv = clip(
            quad_curv([p[0] for p in pts], [p[1] for p in pts]), -0.05, 0.05
        )
    else:
        curv = 0.0
    m3 = sum(d[-3:]) / 3.0 if d else 0.0
    fav = clip((g.get("favorites") or 0) / max(visits, 1), 0.0, 0.2)
    sess = clip(g.get("avg_session_min") or 0.0, 0.0, 40.0)
    need = (100000 - visits) / 30.0
    loglvl = math.log(max(lvl, 1.0))
    trust = min(npts, 5) / 5.0
    return [
        loglvl,
        (loglvl - 7.0) ** 2,
        clip(b, -0.1, 0.4),
        clip(b * trust, -0.1, 0.4),
        clip(b7, -0.1, 0.4),
        clip(b7 * trust, -0.1, 0.4),
        clip(b - drift_est, -0.15, 0.4),
        clip(resid, -1.5, 1.5),
        min(abs(resid), 1.5),
        fav,
        (fav - 0.07) ** 2,
        sess,
        (sess - 18.0) ** 2 / 100.0,
        math.log(max(age, 1)),
        1.0 if 10 <= age <= 45 else 0.0,
        float(npts),
        math.log(max(m3, 1.0)),
        min(lvl / need if need > 0 else 0.0, 3.0),
        drift_est,
        curv,
        min(abs(curv), 0.05),
        1.0 if 650.0 <= lvl <= 2100.0 else 0.0,
        1.0 if curv > 0.01 else 0.0,
    ]


def breakout_prob(feats):
    z = INTERCEPT
    for w, x, mu, sd in zip(WEIGHTS, feats, MEANS, STDS):
        z += w * (x - mu) / sd
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700.0 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_games(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    if not games:
        return []
    established = [g for g in games if (g.get("visits") or 0) >= 25000]
    drift_est = platform_drift(established if len(established) >= 5 else games)
    drift_all = platform_drift(games)
    # No-breakout week: platform shrinking on both measures. In the 12
    # practice snapshots this rule fires exactly on the three no-breakout
    # weeks and on no breakout week.
    if drift_all < EMPTY_DRIFT_ALL and drift_est < EMPTY_DRIFT_EST:
        return []
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        feats = game_features(g, drift_est)
        if abs(feats[7]) > RESID_GATE:
            continue  # spike/fade: last 3 days off its own trend line
        p = breakout_prob(feats)
        scored.append((p, str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = [gid for p, gid in scored if p >= PICK_THRESHOLD][:MAX_PICKS]
    if not picks and scored and scored[0][0] > 0.0:
        # Not a no-breakout week but nothing cleared the bar: the single
        # best guess still beats a certain zero on a breakout week.
        picks = [scored[0][1]]
    return picks


def find_case():
    """Locate the one <id>.in under /input; argv overrides for local runs."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    input_dir = "/input"
    if len(sys.argv) == 2:
        input_dir = sys.argv[1]
    names = sorted(
        name for name in os.listdir(input_dir) if name.endswith(".in")
    )
    if not names:
        raise SystemExit("no .in file under %s" % input_dir)
    case_id = names[0][:-3]
    return os.path.join(input_dir, names[0]), "/output/%s.out" % case_id


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_games(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
