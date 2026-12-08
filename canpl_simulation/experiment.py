from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import poisson, t

from .config import ExperimentConfig, Weights
from .cpl import Club, Match
from .model import GoalModel

METRICS = ("points_mae", "goals_per_match", "draw_rate")
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Interval:
    mean: float
    lower: float
    upper: float


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    metrics: FloatArray
    club_points: FloatArray


@dataclass(frozen=True)
class ExperimentResult:
    clubs: tuple[Club, ...]
    match_count: int
    observed: tuple[float, float, float]
    scenarios: tuple[ScenarioResult, ...]


def interval(values: FloatArray) -> Interval:
    mean = float(values.mean())
    half_width = float(t.ppf(0.975, len(values) - 1)) * float(values.std(ddof=1))
    half_width /= len(values) ** 0.5
    return Interval(mean, mean - half_width, mean + half_width)


def run_backtest(
    config: ExperimentConfig,
    model: GoalModel,
    matches: list[Match],
    clubs: dict[str, Club],
) -> ExperimentResult:
    ordered = sorted(clubs.items(), key=lambda item: item[1].rank)
    club_positions = {team: index for index, (team, _) in enumerate(ordered)}
    home = np.array([club_positions[match.home] for match in matches])
    away = np.array([club_positions[match.away] for match in matches])
    actual_points = np.array([club.points for _, club in ordered])
    observed = (
        0.0,
        sum(match.home_goals + match.away_goals for match in matches) / len(matches),
        sum(match.home_goals == match.away_goals for match in matches) / len(matches),
    )

    streams = np.random.SeedSequence(config.seed).spawn(config.replications)
    uniforms = np.stack(
        [np.random.default_rng(stream).random((len(matches), 2)) for stream in streams]
    )
    uniforms = np.maximum(uniforms, np.finfo(np.float64).tiny)
    scenarios = (
        ("league_average", Weights(0, 0, 0)),
        ("goals_only", Weights(config.weights.goal, 0, 0)),
        ("weighted", config.weights),
    )
    results = []
    for name, weights in scenarios:
        rates = np.array([model.expected_goals(match, weights) for match in matches])
        scores = np.asarray(poisson.ppf(uniforms, rates), dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError(f"Could not sample finite goal totals for {name}.")
        club_points = season_points(scores, home, away, len(ordered))
        metrics = np.column_stack(
            (
                np.mean(np.abs(club_points - actual_points), axis=1),
                scores.sum(axis=(1, 2)) / len(matches),
                (scores[:, :, 0] == scores[:, :, 1]).mean(axis=1),
            )
        )
        results.append(ScenarioResult(name, metrics, club_points))
    return ExperimentResult(
        tuple(club for _, club in ordered), len(matches), observed, tuple(results)
    )


def season_points(
    scores: FloatArray, home: NDArray[np.intp], away: NDArray[np.intp], club_count: int
) -> FloatArray:
    home_goals, away_goals = scores[:, :, 0], scores[:, :, 1]
    draws = home_goals == away_goals
    points = np.zeros((len(scores), club_count))
    np.add.at(points.T, home, (3 * (home_goals > away_goals) + draws).T)
    np.add.at(points.T, away, (3 * (away_goals > home_goals) + draws).T)
    return points
