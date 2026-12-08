import math
from collections import Counter
from dataclasses import dataclass

from .config import Weights
from .cpl import Discipline, Match


@dataclass(frozen=True)
class ClubRates:
    attack: float = 1.0
    concession: float = 1.0
    yellow_excess: float = 0.0
    red_excess: float = 0.0


@dataclass(frozen=True)
class GoalModel:
    home_mean: float
    away_mean: float
    clubs: dict[str, ClubRates]

    def expected_goals(self, match: Match, weights: Weights) -> tuple[float, float]:
        home = self.clubs.get(match.home, ClubRates())
        away = self.clubs.get(match.away, ClubRates())
        return (
            goal_rate(self.home_mean, home, away, weights),
            goal_rate(self.away_mean, away, home, weights),
        )


def goal_rate(
    base: float, side: ClubRates, opponent: ClubRates, weights: Weights
) -> float:
    log_rate = (
        math.log(base)
        + weights.goal * (math.log(side.attack) + math.log(opponent.concession))
        - weights.yellow_card * side.yellow_excess
        - weights.red_card * side.red_excess
    )
    if not math.isfinite(log_rate):
        raise ValueError("The configured weights produced a non-finite log goal rate.")
    return math.exp(log_rate)


def fit_model(
    matches: list[Match], discipline: list[dict[str, Discipline]], prior: float
) -> GoalModel:
    home_mean = sum(match.home_goals for match in matches) / len(matches)
    away_mean = sum(match.away_goals for match in matches) / len(matches)
    if min(home_mean, away_mean) <= 0:
        raise ValueError(
            "Training data must include goals from both home and away clubs."
        )
    league_goals = (home_mean + away_mean) / 2

    appearances: Counter[str] = Counter()
    scored: Counter[str] = Counter()
    conceded: Counter[str] = Counter()
    for match in matches:
        appearances.update((match.home, match.away))
        scored.update({match.home: match.home_goals, match.away: match.away_goals})
        conceded.update({match.home: match.away_goals, match.away: match.home_goals})

    card_games: Counter[str] = Counter()
    yellow: Counter[str] = Counter()
    red: Counter[str] = Counter()
    for season in discipline:
        for team, totals in season.items():
            card_games[team] += totals.matches
            yellow[team] += totals.yellow
            red[team] += totals.red
    league_yellow = yellow.total() / card_games.total()
    league_red = red.total() / card_games.total()

    clubs = {
        team: ClubRates(
            attack=smoothed_rate(scored[team], games, league_goals, prior)
            / league_goals,
            concession=smoothed_rate(conceded[team], games, league_goals, prior)
            / league_goals,
            yellow_excess=smoothed_rate(
                yellow[team], card_games[team], league_yellow, prior
            )
            - league_yellow,
            red_excess=smoothed_rate(red[team], card_games[team], league_red, prior)
            - league_red,
        )
        for team, games in appearances.items()
    }
    return GoalModel(home_mean, away_mean, clubs)


def smoothed_rate(total: int, games: int, league_rate: float, prior: float) -> float:
    return (total + prior * league_rate) / (games + prior)
