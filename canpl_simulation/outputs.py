import csv
from collections.abc import Iterable
from pathlib import Path

from .experiment import METRICS, ExperimentResult, interval


def write_csv(
    path: Path, columns: tuple[str, ...], rows: Iterable[tuple[object, ...]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)


def write_results(output: Path, result: ExperimentResult) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / "replications.csv",
        ("scenario", "replication", *METRICS),
        (
            (scenario.name, index, *metrics)
            for scenario in result.scenarios
            for index, metrics in enumerate(scenario.metrics, start=1)
        ),
    )
    write_summary(output, result)
    write_csv(
        output / "club_points.csv",
        ("scenario", "actual_rank", "club", "actual_points", "mean_points"),
        (
            (
                scenario.name,
                club.rank,
                club.name,
                club.points,
                float(scenario.club_points[:, index].mean()),
            )
            for scenario in result.scenarios
            for index, club in enumerate(result.clubs)
        ),
    )
    weighted = result.scenarios[-1]
    comparisons = []
    for baseline in result.scenarios[:-1]:
        for column, metric in enumerate(METRICS):
            estimate = interval(
                weighted.metrics[:, column] - baseline.metrics[:, column]
            )
            comparisons.append(
                (baseline.name, metric, estimate.mean, estimate.lower, estimate.upper)
            )
    write_csv(
        output / "paired_differences.csv",
        ("baseline", "metric", "weighted_minus_baseline", "ci95_lower", "ci95_upper"),
        comparisons,
    )


def write_summary(output: Path, result: ExperimentResult) -> None:
    summary = []
    for scenario in result.scenarios:
        for column, (metric, observed) in enumerate(
            zip(METRICS, result.observed, strict=True)
        ):
            estimate = interval(scenario.metrics[:, column])
            summary.append(
                (
                    scenario.name,
                    metric,
                    observed,
                    estimate.mean,
                    estimate.lower,
                    estimate.upper,
                )
            )
            if metric == "points_mae":
                print(
                    f"{scenario.name:15} points MAE {estimate.mean:5.2f} "
                    f"(95% CI {estimate.lower:.2f} to {estimate.upper:.2f})"
                )
    write_csv(
        output / "scenario_summary.csv",
        ("scenario", "metric", "observed", "mean", "ci95_lower", "ci95_upper"),
        summary,
    )
