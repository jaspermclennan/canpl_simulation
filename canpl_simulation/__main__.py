import argparse
from pathlib import Path

from .config import read_config
from .cpl import CplClient, Discipline, Match
from .experiment import run_backtest
from .model import fit_model
from .outputs import write_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest CPL regular-season simulations."
    )
    parser.add_argument("--config", type=Path, default=Path("experiment.toml"))
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--refresh", action="store_true", help="Download fresh CPL data."
    )
    args = parser.parse_args()

    try:
        config = read_config(args.config)
        client = CplClient(args.cache, refresh=args.refresh)
        training_matches: list[Match] = []
        discipline: list[dict[str, Discipline]] = []
        for year in config.training_seasons:
            matches, clubs = client.regular_season(year)
            training_matches.extend(matches)
            discipline.append(client.discipline(year, set(clubs)))
        model = fit_model(training_matches, discipline, config.prior_matches)
        matches, clubs = client.regular_season(config.evaluation_season)
        result = run_backtest(config, model, matches, clubs)
        print(f"Training fixtures: {len(training_matches)}")
        print(f"{config.evaluation_season} evaluation fixtures: {result.match_count}")
        write_results(args.out, result)
        print(f"CSV results written to {args.out}")
    except (KeyError, OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
