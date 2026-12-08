import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cpl import SEASONS


@dataclass(frozen=True)
class Weights:
    goal: float
    yellow_card: float
    red_card: float


@dataclass(frozen=True)
class ExperimentConfig:
    training_seasons: tuple[int, ...]
    evaluation_season: int
    replications: int
    seed: int
    prior_matches: float
    weights: Weights


def positive_integer(data: dict[str, Any], key: str, minimum: int) -> int:
    value = data[key]
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}.")
    return value


def nonnegative_number(data: dict[str, Any], key: str) -> float:
    value = data[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a finite, nonnegative number.")
    return float(value)


def read_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as source:
        data = tomllib.load(source)
    evaluation = positive_integer(data, "evaluation_season", 1)
    training = data["training_seasons"]
    if not isinstance(training, list) or not training:
        raise ValueError("training_seasons must be a nonempty list of years.")
    if any(type(year) is not int or year not in SEASONS for year in training):
        raise ValueError(f"Supported years are {', '.join(map(str, SEASONS))}.")
    if evaluation not in SEASONS or any(year >= evaluation for year in training):
        raise ValueError("Choose a supported evaluation year after all training years.")
    if len(set(training)) != len(training):
        raise ValueError("Each training season must appear only once.")
    prior = nonnegative_number(data, "prior_matches")
    if not prior:
        raise ValueError("prior_matches must be greater than zero.")
    weights = data["weights"]
    names = ("goal", "yellow_card", "red_card")
    if not isinstance(weights, dict) or set(weights) != set(names):
        raise ValueError("Set goal, yellow_card, and red_card in the weights table.")
    return ExperimentConfig(
        training_seasons=tuple(sorted(training)),
        evaluation_season=evaluation,
        replications=positive_integer(data, "replications", 2),
        seed=positive_integer(data, "seed", 0),
        prior_matches=prior,
        weights=Weights(*(nonnegative_number(weights, name) for name in names)),
    )
