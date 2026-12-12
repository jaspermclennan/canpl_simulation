"""
CSC 446 Project: Discrete-event simulation of the Canadian Premier League (CPL) season.

Each match is a small discrete-event simulation over a 90-minute clock:
  - goals for each team arrive as a Poisson process (exponential gaps between goals)
  - the next event is taken from a Future Event List (FEL), the clock jumps to it,
    and the state (score) is updated
  - the match ends at the MATCH_END event at t = 90

A season = all 112 fixtures of 2025. We repeat the season R times and compare two models:
  Model A: league average  - every team scores at the historical home/away average
  Model B: team strength   - average x (team attack ratio) x (opponent defence ratio)
Parameters come from 2023-2024 only; 2025 results are used only to measure error.

Run:  python cpl_sim.py      (needs numpy, scipy, pandas, matplotlib)
"""
import heapq
import math
import os
import random

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 446          # root seed (reproducibility)
R = 1000            # replications
MATCH_LEN = 90.0    # minutes
SHRINK = 8          # prior matches used to shrink team ratios toward the league mean
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures")
DATA_OUT = os.path.join(HERE, "..", "output")   # within- and across-replication data
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA_OUT, exist_ok=True)


# ---------------------------------------------------------------- data
def load_season(year):
    df = pd.read_csv(f"{DATA}/results_{year}.csv")
    goals = df["score"].str.split("–", expand=True).astype(int)
    df["hg"], df["ag"] = goals[0], goals[1]
    return df[["home", "away", "hg", "ag"]]


train = pd.concat([load_season(2023), load_season(2024)], ignore_index=True)   # 224 matches
test = load_season(2025)                                                       # 112 matches
standings = pd.read_csv(f"{DATA}/standings.csv")
actual_pts = standings[standings.season == 2025].set_index("team")["Pts"]
TEAMS = sorted(actual_pts.index)


# ---------------------------------------------------------------- input parameters
mu_home = train.hg.mean()            # mean goals of the home side
mu_away = train.ag.mean()            # mean goals of the away side
league = (train.hg.sum() + train.ag.sum()) / (2 * len(train))   # goals per team per match

attack, defence = {}, {}
for t in TEAMS:
    home, away = train[train.home == t], train[train.away == t]
    games = len(home) + len(away)
    scored = home.hg.sum() + away.ag.sum()
    conceded = home.ag.sum() + away.hg.sum()
    # shrink toward league mean using SHRINK "prior" matches
    attack[t] = (scored + SHRINK * league) / (games + SHRINK) / league
    defence[t] = (conceded + SHRINK * league) / (games + SHRINK) / league


def match_rates(home, away, model):
    """Expected goals per 90 minutes for (home, away)."""
    if model == "A":
        return mu_home, mu_away
    return mu_home * attack[home] * defence[away], mu_away * attack[away] * defence[home]


# ---------------------------------------------------------------- the DES of one match
def exp_time(rng, rate):
    """Exponential inter-arrival time by the inverse-transform method."""
    return -math.log(1.0 - rng.random()) / rate


def simulate_match(lam_home, lam_away, rng_home, rng_away, log=None):
    """
    Event-driven simulation of one 90-minute match.
    lam_* are goals per 90 minutes; the per-minute rate is lam/90.
    Separate random streams for the two teams (common random numbers between models).
    """
    clock = 0.0
    state = {"home": 0, "away": 0}           # system state: the score
    fel = []                                 # future event list, ordered by time
    heapq.heappush(fel, (MATCH_LEN, "MATCH_END"))
    heapq.heappush(fel, (exp_time(rng_home, lam_home / MATCH_LEN), "HOME_GOAL"))
    heapq.heappush(fel, (exp_time(rng_away, lam_away / MATCH_LEN), "AWAY_GOAL"))

    while True:
        clock, event = heapq.heappop(fel)    # timing routine: next event, advance clock
        if event == "MATCH_END":
            break
        if event == "HOME_GOAL":             # event routine: update state, schedule next goal
            state["home"] += 1
            heapq.heappush(fel, (clock + exp_time(rng_home, lam_home / MATCH_LEN), "HOME_GOAL"))
        else:
            state["away"] += 1
            heapq.heappush(fel, (clock + exp_time(rng_away, lam_away / MATCH_LEN), "AWAY_GOAL"))
        if log is not None:
            log.append((clock, event, state["home"], state["away"]))
    return state["home"], state["away"]


# ---------------------------------------------------------------- one season
def simulate_season(model, rep, log=None):
    """Plays every 2025 fixture once. Returns points per team, goals per match, draw share.
    If log is a list, within-replication data is appended to it: one dict per fixture with the
    score, every goal event (time, team) and the running points table after that fixture."""
    points = dict.fromkeys(TEAMS, 0)
    total_goals = draws = 0
    for i, m in enumerate(test.itertuples()):
        # the same seed for a given (replication, fixture) in both models = common random numbers
        rng_h = random.Random(f"{SEED}-{rep}-{i}-home")
        rng_a = random.Random(f"{SEED}-{rep}-{i}-away")
        lh, la = match_rates(m.home, m.away, model)
        events = [] if log is not None else None
        hg, ag = simulate_match(lh, la, rng_h, rng_a, events)
        total_goals += hg + ag
        if hg > ag:
            points[m.home] += 3
        elif hg < ag:
            points[m.away] += 3
        else:
            points[m.home] += 1
            points[m.away] += 1
            draws += 1
        if log is not None:
            log.append({"fixture": i + 1, "home": m.home, "away": m.away, "lam_home": lh, "lam_away": la,
                        "home_goals": hg, "away_goals": ag, "events": events, "points": dict(points)})
    return np.array([points[t] for t in TEAMS]), total_goals / len(test), draws / len(test)


def save_data(results, actual):
    """Writes the across-replication and within-replication data files to output/."""
    # Across replications: one row per simulated season (model, replication)
    rows = []
    for model in ("A", "B"):
        res = results[model]
        for rep in range(R):
            row = {"model": model, "root_seed": SEED, "replication_index": rep,
                   "points_mae": res["mae"][rep], "goals_per_match": res["goals"][rep],
                   "draw_rate_fraction": res["draw"][rep]}
            row.update({f"points_{t}": int(res["pts"][rep][j]) for j, t in enumerate(TEAMS)})
            rows.append(row)
    os.makedirs(os.path.join(DATA_OUT, "cpl-review"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_OUT, "cpl-review", "replication-results.csv"), index=False)

    # Within one replication (replication 0, both models): every match, every goal event,
    # and how the points table evolves fixture by fixture
    matches, events = [], []
    for model in ("A", "B"):
        log = []
        simulate_season(model, 0, log)
        for f in log:
            row = {"model": model, "replication_index": 0, "fixture": f["fixture"], "home": f["home"],
                   "away": f["away"], "lambda_home": round(f["lam_home"], 4), "lambda_away": round(f["lam_away"], 4),
                   "home_goals": f["home_goals"], "away_goals": f["away_goals"]}
            row.update({f"points_after_{t}": f["points"][t] for t in TEAMS})
            matches.append(row)
            for t, ev, sh, sa in f["events"]:
                events.append({"model": model, "replication_index": 0, "fixture": f["fixture"],
                               "home": f["home"], "away": f["away"], "clock_min": round(float(t), 3),
                               "event": ev, "home_score": sh, "away_score": sa})
    pd.DataFrame(matches).to_csv(os.path.join(DATA_OUT, "within_replication_matches.csv"), index=False)
    pd.DataFrame(events).to_csv(os.path.join(DATA_OUT, "within_replication_events.csv"), index=False)
    print("\nSaved data to output/: cpl-review/replication-results.csv (across replications), "
          "within_replication_matches.csv and within_replication_events.csv (within replication 0)")


def t_interval(x, alpha=0.05):
    x = np.asarray(x, float)
    half = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


# ---------------------------------------------------------------- main
def main():
    actual = actual_pts.loc[TEAMS].values
    print(f"Training: {len(train)} matches, home mean {mu_home:.3f}, away mean {mu_away:.3f}")

    # 1) Input modelling: chi-square goodness of fit of goals to Poisson
    print("\nChi-square goodness of fit (2023-24 goals vs Poisson)")
    for col, name in (("hg", "Home"), ("ag", "Away")):
        x = train[col].values
        lam, n = x.mean(), len(x)
        obs = [int(np.sum(x == k)) for k in range(4)] + [int(np.sum(x >= 4))]            # bins 0,1,2,3,4+
        exp = [float(n * stats.poisson.pmf(k, lam)) for k in range(4)] + [float(n * stats.poisson.sf(3, lam))]
        chi2 = sum((o - e) ** 2 / e for o, e in zip(obs, exp))
        df = len(obs) - 1 - 1                                                   # one estimated parameter
        p = stats.chi2.sf(chi2, df)
        print(f"  {name}: lambda={lam:.3f}  observed={obs}  expected={[round(e, 1) for e in exp]}"
              f"  chi2={chi2:.2f}  df={df}  p={p:.3f}")
    r, p = stats.pearsonr(train.hg, train.ag)
    print(f"  Correlation home vs away goals: r={r:.3f} (p={p:.3f})")

    # 2) Replications
    results = {}
    for model in ("A", "B"):
        pts, mae, goals, draw = [], [], [], []
        for rep in range(R):
            p_, g_, d_ = simulate_season(model, rep)
            pts.append(p_)
            mae.append(np.abs(p_ - actual).mean())
            goals.append(g_)
            draw.append(d_)
        results[model] = {
            "pts": np.array(pts),
            "mae": np.array(mae),
            "goals": np.array(goals),
            "draw": np.array(draw),
        }

    print(f"\nObserved 2025: goals/match {(test.hg + test.ag).mean():.2f}, draw rate {(test.hg == test.ag).mean():.1%}")
    print(f"\nResults over R = {R} replications (95% t confidence intervals)")
    for model, label in (("A", "League average"), ("B", "Team strength")):
        res = results[model]
        m, lo, hi = t_interval(res["mae"])
        print(f"  Model {model} ({label}): points MAE {m:.2f} ({lo:.2f}-{hi:.2f}), "
              f"S={res['mae'].std(ddof=1):.2f}, goals/match {res['goals'].mean():.2f}, "
              f"draw rate {res['draw'].mean():.1%}")

    # 3) Paired comparison (common random numbers)
    diff = results["A"]["mae"] - results["B"]["mae"]
    m, lo, hi = t_interval(diff)
    print(f"\nPaired difference MAE(A) - MAE(B): {m:.2f} (95% CI {lo:.2f} to {hi:.2f}), "
          f"S_diff={diff.std(ddof=1):.2f}")

    # 4) Is R large enough?  R >= (t * S / eps)^2
    eps = 0.15
    for model in ("A", "B"):
        S = results[model]["mae"].std(ddof=1)
        need = math.ceil((stats.t.ppf(0.975, R - 1) * S / eps) ** 2)
        print(f"  Replications needed for half-width {eps}: model {model}: {need}")

    # 5) Club prediction intervals (model B)
    print("\nModel B club points: mean, 95% prediction interval, actual")
    pts = results["B"]["pts"]
    for i, t in enumerate(TEAMS):
        lo, hi = np.percentile(pts[:, i], [2.5, 97.5])
        inside = "yes" if lo <= actual[i] <= hi else "NO"
        print(f"  {t}: {pts[:, i].mean():5.1f}  [{lo:.0f}, {hi:.0f}]  actual {actual[i]}  inside: {inside}")

    save_data(results, actual)
    make_figures(results, actual)


def make_figures(results, actual):
    blue, orange = "#257de0", "#f47230"

    # Figure 1: goal distribution vs Poisson
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, col, name in ((axes[0], "hg", "Home"), (axes[1], "ag", "Away")):
        x = train[col].values
        k = np.arange(0, x.max() + 1)
        ax.bar(k - 0.2, [np.sum(x == v) for v in k], 0.4, color=blue, label="Observed")
        ax.bar(k + 0.2, len(x) * stats.poisson.pmf(k, x.mean()), 0.4, color=orange, label="Poisson fit")
        ax.set_title(f"{name} goals, 2023-24"); ax.set_xlabel("Goals in match"); ax.legend()
    axes[0].set_ylabel("Matches")
    fig.tight_layout(); fig.savefig(f"{OUT}/goals_fit.png", dpi=200); plt.close(fig)

    # Figure 2: club prediction intervals vs actual (model B)
    pts = results["B"]["pts"]
    order = np.argsort(pts.mean(0))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for y, i in enumerate(order):
        lo, hi = np.percentile(pts[:, i], [2.5, 97.5])
        ax.plot([lo, hi], [y, y], color=blue, lw=2)
        ax.plot(pts[:, i].mean(), y, "o", color=blue)
        ax.plot(actual[i], y, "D", color=orange)
    ax.set_yticks(range(len(TEAMS)), [TEAMS[i] for i in order])
    ax.plot([], [], "o-", color=blue, label="Simulated mean, 95% PI")
    ax.plot([], [], "D", color=orange, label="Actual 2025")
    ax.set_xlabel("Points"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/club_intervals.png", dpi=200); plt.close(fig)

    # Figure 3: one simulated match over time (Forge vs Valour)
    log = [(0.0, "START", 0, 0)]
    lh, la = match_rates("FOR", "VAL", "B")
    simulate_match(lh, la, random.Random("demo-home-3"), random.Random("demo-away-3"), log)
    log.append((MATCH_LEN, "END", log[-1][2], log[-1][3]))
    fig, ax = plt.subplots(figsize=(7, 2.8))
    times = [e[0] for e in log]
    ax.step(times, [e[2] for e in log], where="post", color=blue, lw=2, label="Forge (home)")
    ax.step(times, [e[3] for e in log], where="post", color=orange, lw=2, label="Valour (away)")
    ax.set_xlim(0, 90); ax.set_xlabel("Simulation clock (minutes)"); ax.set_ylabel("Goals"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/match_timeline.png", dpi=200); plt.close(fig)
    print("\nDemo match events:", [(round(float(t), 1), e) for t, e, _, _ in log])

    # Figure 4: MAE across replications
    fig, ax = plt.subplots(figsize=(7, 3))
    bins = np.linspace(min(results["A"]["mae"].min(), results["B"]["mae"].min()),
                       max(results["A"]["mae"].max(), results["B"]["mae"].max()), 40)
    ax.hist(results["A"]["mae"], bins, alpha=0.6, color=orange, label="Model A: league average")
    ax.hist(results["B"]["mae"], bins, alpha=0.6, color=blue, label="Model B: team strength")
    ax.set_xlabel("Points MAE in one replication"); ax.set_ylabel("Replications"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/mae_hist.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
