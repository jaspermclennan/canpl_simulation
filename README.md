# CSC 446 Simulation Project — Canadian Premier League

This Option A starter tests whether historical scoring and discipline improve a simulation of CPL regular-season standings. The default experiment trains on 2023–2024 and replays the 2025 regular-season fixtures.

## Run the backtest

From this repository, use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m canpl_simulation
```

The first run downloads the public CPL feeds into `data/`. Subsequent runs use those snapshots. Use `--refresh` for fresh data, `--cache PATH` for a different cache, and `--out PATH` to preserve separate experiments. Run `python -m canpl_simulation --help` for the full command options.

## Change the experiment

Edit [experiment.toml](experiment.toml), or copy it and pass `--config PATH`. Training seasons must precede the evaluation season. Calendar years 2021–2026 are supported for the historical data. The default run uses 1,000 independent replications. Each replication simulates one complete regular season.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `goal` | 1.00 | Exponent on the club attack ratio and the opponent concession ratio. Higher values amplify historical scoring differences. Both team-based scenarios use this value. |
| `yellow_card` | 0.10 | Penalty on the log goal rate per yellow card per game above the training league average. |
| `red_card` | 0.75 | Penalty on the log goal rate per red card per game above the training league average. |
| `prior_matches` | 8 | Weight given to the league rate when smoothing each club rate. |
| `seed` | 446 | Root seed used to derive one random stream per replication. |

The league-average baseline uses a common home scoring rate and a common away scoring rate. The goals-only baseline adds the club scoring and opponent concession rates. The weighted scenario also uses discipline. Set both card weights to zero to match the goals-only baseline. Keep the seed fixed across weight configurations for matched comparisons.

## Data and model

- The CPL `matches` feed provides fixtures and final scores. The regular-season stage IDs exclude playoff matches. The `standings` feed checks reconstructed matches played, goals scored and points for each club.
- The supplied `stats/teams` feed provides historical yellow cards, red cards (including second-yellow dismissals) and games played. Its figures include playoff matches for qualifying teams. Each rate uses the games played in the same feed.
- Each simulated match draws an independent Poisson goal total for each side. Historical rates estimate expected goals before kickoff. A club without training history starts at league-average rates. Team IDs link seasons, and club labels come from the API.
- The 2025 scores and standings serve as observed references for evaluation. The model uses scoring and discipline records from earlier seasons only.

## Read the results

| Output | Contents |
| --- | --- |
| `results/replications.csv` | Points mean absolute error (MAE), goals per match, and draw fraction for each replication and scenario. |
| `results/scenario_summary.csv` | Scenario means, observed values, and 95% Student t confidence intervals across replications. |
| `results/club_points.csv` | Simulated mean points alongside the official points and rank for each club. |
| `results/paired_differences.csv` | Weighted minus baseline estimates and 95% intervals using matching replications. For points MAE, a negative difference favours the weighted scenario. |

Points MAE measures the average absolute gap between simulated and observed season points across clubs in one replication. The intervals quantify simulation uncertainty conditional on the chosen historical inputs, weights and evaluation fixtures. The card coefficients are exploratory. They describe how historical discipline changes the modeled goal rate, without modeling when a card is shown.

The [Google Docs working draft](https://docs.google.com/document/d/1c2DRt3p07O1yEpRoY9vZZVncINfwdcmiEQBK2yA_5Kw/edit) records the first backtest and the planned weight sensitivity analysis.
