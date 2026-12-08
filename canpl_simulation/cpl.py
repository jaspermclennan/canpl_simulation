import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

API_ROOT = "https://api-sdp.cplsoccer.com/v1/cpl/football/seasons"
SEASONS = {
    2021: ("2f07c39671b84933ad7bb1e1958a7427", "23fc8fcd46fc46f3bcd963711fcdb603"),
    2022: ("046f0ab31ba641c7b7bf27eb0dda4b9d", "dbaa117bb8114f74a7ba83b8f6d118dc"),
    2023: ("fc0855108c9044218a84fc5d2bee0000", "54c9435e7f0a4b27acfdbe8efd088db0"),
    2024: ("6fb9e6fae4f24ce9bf4fa3172616a762", "245836c973694113ae449ef0faf4bdb2"),
    2025: ("fd43e1d61dfe4396a7356bc432de0007", "c207bd2d353d471ebf760f6cb2c2ffc6"),
    2026: ("c479ab0916a24c3390f1ce2c021ace54", "81adc27d4b834522b8320d3c46cf3988"),
}


@dataclass(frozen=True)
class Match:
    home: str
    away: str
    home_goals: int
    away_goals: int


@dataclass(frozen=True)
class Club:
    name: str
    rank: int
    points: int


@dataclass(frozen=True)
class Discipline:
    matches: int
    yellow: int
    red: int


class CplClient:
    def __init__(self, cache: Path, *, refresh: bool = False) -> None:
        self.cache = cache
        self.refresh = refresh

    def fetch(self, year: int, endpoint: str) -> list[dict[str, Any]]:
        target = self.cache / f"{year}-{endpoint.replace('/', '_')}.json"
        field = "matches" if endpoint == "matches" else "teams"
        if target.is_file() and not self.refresh:
            return self.rows(target.read_bytes(), field, str(target))

        season, _ = SEASONS[year]
        url = f"{API_ROOT}/cpl::Football_Season::{season}/{endpoint}?locale=en-US"
        try:
            with urlopen(url, timeout=20) as response:
                payload = response.read()
        except URLError as error:
            raise ValueError(
                f"CPL API failed for {year} {endpoint}: {error}"
            ) from error
        rows = self.rows(payload, field, url)
        self.cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache, delete=False) as temporary:
            temporary.write(payload)
        Path(temporary.name).replace(target)
        return rows

    @staticmethod
    def rows(payload: bytes, field: str, source: str) -> list[dict[str, Any]]:
        data = json.loads(payload)
        rows = data.get(field) if isinstance(data, dict) else None
        if (
            not isinstance(rows, list)
            or not rows
            or any(not isinstance(row, dict) for row in rows)
        ):
            raise ValueError(f"Expected a nonempty {field} list from {source}.")
        return rows

    def regular_season(self, year: int) -> tuple[list[Match], dict[str, Club]]:
        _, stage = SEASONS[year]
        rows = [
            row
            for row in self.fetch(year, "matches")
            if (row["matchSet"] or {}).get("stageId") == f"cpl::Football_Stage::{stage}"
        ]
        if not rows or any(row["status"] != "FINISHED" for row in rows):
            raise ValueError(f"{year} requires a complete regular-season schedule.")
        if len({row["matchId"] for row in rows}) != len(rows):
            raise ValueError(f"{year} contains duplicate fixture IDs.")
        matches = [
            Match(
                row["home"]["teamId"],
                row["away"]["teamId"],
                count(row["providerHomeScore"], "home score"),
                count(row["providerAwayScore"], "away score"),
            )
            for row in sorted(
                rows, key=lambda row: (row["matchDateUtc"], row["matchId"])
            )
        ]
        return matches, self.checked_standings(year, matches)

    def checked_standings(self, year: int, matches: list[Match]) -> dict[str, Club]:
        played: Counter[str] = Counter()
        goals: Counter[str] = Counter()
        points: Counter[str] = Counter()
        for match in matches:
            if match.home == match.away:
                raise ValueError(
                    f"{year} includes a fixture with the same team on both sides."
                )
            played.update((match.home, match.away))
            goals.update({match.home: match.home_goals, match.away: match.away_goals})
            points[match.home] += match_points(match.home_goals, match.away_goals)
            points[match.away] += match_points(match.away_goals, match.home_goals)

        clubs = {}
        for row in self.fetch(year, "standings"):
            team = row["teamId"]
            stats = stat_values(row)
            if (played[team], goals[team], points[team]) != (
                stats["matches-played"],
                stats["goals-for"],
                stats["points"],
            ):
                raise ValueError(
                    f"{year} fixtures disagree with the league table for {team}."
                )
            clubs[team] = Club(row["mediaName"], stats["rank"], points[team])
        if clubs.keys() != played.keys():
            raise ValueError(f"{year} fixtures and league table list different clubs.")
        return clubs

    def discipline(self, year: int, teams: set[str]) -> dict[str, Discipline]:
        discipline = {}
        for row in self.fetch(year, "stats/teams"):
            stats = stat_values(row)
            discipline[row["teamId"]] = Discipline(
                count(stats["games-played"], "games played"),
                count(stats["yellow-cards"], "yellow cards"),
                count(stats["red-cards"], "red cards"),
            )
        if discipline.keys() != teams or any(
            item.matches == 0 for item in discipline.values()
        ):
            raise ValueError(f"{year} discipline data must cover every league club.")
        return discipline


def stat_values(row: dict[str, Any]) -> dict[str, Any]:
    return {stat["statsId"]: stat["statsValue"] for stat in row["stats"]}


def count(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a nonnegative integer for {label}.")
    return value


def match_points(goals: int, conceded: int) -> int:
    return 3 if goals > conceded else int(goals == conceded)
