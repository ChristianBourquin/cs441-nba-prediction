# NBA Home-Win Prediction — CS 441 Final Project (Fall 2026)

**Team:** Shriman Vijayakumar (svija5), Fortis Variano (fvari2), Christian Bourquin (cb77)

Before each NBA regular-season game, we predict whether the home team will win, using only information available before tip-off. We compare simple baselines (always pick the home team, season win-% rule, Elo rating) with logistic regression, a decision tree, and a random forest, using two feature sets. Settings are chosen on a validation season. The final models are then scored once on a held-out test season.

## Results (held-out 2024–25 season, 1,152 games)

| Model | Accuracy | 95% CI (Wilson) | Log loss | ROC AUC |
|---|---|---|---|---|
| Always pick home team | 54.9% | 52.1–57.8% | — | — |
| Season win-% rule | 65.0% | 62.2–67.7% | — | — |
| Elo rating | 65.5% | 62.7–68.2% | 0.619 | 0.715 |
| Decision tree (basic features) | 61.4% | 58.5–64.1% | 0.643 | 0.663 |
| Random forest (extended features) | 66.3% | 63.5–69.0% | 0.612 | 0.717 |
| Logistic regression (basic features) | 66.8% | 64.1–69.5% | 0.614 | 0.715 |
| **Logistic regression (extended features) — selected on validation** | **66.5%** | 63.7–69.2% | **0.605** | **0.725** |

The selected model beats always-home by 11.6 percentage points (exact McNemar p < 0.001). It is **not** significantly different from Elo (+1.0 pt, Holm-adjusted p = 0.82) or from logistic regression with basic features (−0.3 pt, Holm-adjusted p = 0.82). The full tables are in `results/`.

## Data

- **Source:** ESPN NBA game schedules and final scores for 2021–22 through 2024–25, from the public [SportsDataverse/hoopR release](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_schedules). This is general game-results data, not a machine-learning or prediction dataset. The original files are in `data/source/`, and their checksums are in `data/source_manifest.json`.
- **Cleaning** (`build_data.py`): we keep regular-season games only, dropping playoffs, play-in games, the All-Star game, NBA Cup finals, and postponed entries. Each season is checked to contain exactly 1,230 games, 30 teams, and 82 games per team. That gives 4,920 games in total (`data/raw/`).
- **Labels and features** (`core.py`): the label is home win (1) or loss (0). Features are computed from each team's earlier games in the same season only, and a game is included only after both teams have played at least 5 games.
- **Spot check:** 20 games (5 per season, at fixed positions to avoid cherry-picking) were checked against ESPN's game pages. All 20 matched on the teams, the home team, and both final scores (`results/manual_audit.csv`).

| Split | Season(s) | Games used |
|---|---|---|
| Train | 2021–22, 2022–23 | 2,303 |
| Validation | 2023–24 | 1,149 |
| Test | 2024–25 | 1,152 |

The code checks that the splits share no game IDs and no dates, and that every feature uses only games played strictly before the predicted game (`results/data_audit.json`).

## Features

- **Basic (6):** each team's wins so far, season points per game, and points per game over its last 5 games. These match our proposal.
- **Extended (26):** for each team: wins, win %, points scored and allowed per game, average margin, last-5 points / win % / margin, rest days, and Elo rating. Also home − away differences for win %, margin, last-5 win %, last-5 margin, rest days, and Elo.

## How to run

```bash
python -m pip install -r requirements.txt
python run_project.py
```

The runner rebuilds the cleaned data from `data/source/`, prepares features, tunes 28 model settings on validation, freezes the selection, then refits on train + validation and scores the test season once.

**Note on the frozen results:** our final run is recorded in `results/selection.json` and `results/test_evaluation_receipt.json`. To prevent re-tuning on test data, the runner refuses to re-score the test set if the code, data, or Python/package versions differ from the frozen run. Our run used Python 3.14.5, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, and matplotlib 3.11.2 (`requirements-lock.txt`). To reproduce from scratch in another environment, delete `results/` and run `python run_project.py`.

Tests: `python -m unittest discover -s tests -v`

## Files

| Path | Contents |
|---|---|
| `build_data.py` | Converts the ESPN source files into the cleaned game table |
| `core.py` | Data validation, pregame features, season splits, accuracy intervals |
| `experiment.py` | Model grid, validation selection, final test evaluation, plots, demo |
| `statistics_utils.py` | Exact McNemar test, Holm correction, 7-day block bootstrap |
| `collect.py` | Optional alternative collector using the NBA Stats API (not used for the final results) |
| `results/test_metrics.csv` | Final test results |
| `results/validation_candidates.csv` | All 28 settings on validation |
| `results/paired_comparisons.csv` | Significance tests |
| `results/figures/` | Accuracy, confusion matrix, and calibration plots |
| `results/test_predictions.csv` | Every test-game prediction |
| `results/high_confidence_errors.csv` | The 20 most confident wrong predictions |

Demo for one historical game: `python experiment.py demo --game-id 401704699`

## Acknowledgments

Game data comes from ESPN, distributed by SportsDataverse/hoopR. Libraries: scikit-learn, pandas, NumPy, SciPy, and matplotlib.
