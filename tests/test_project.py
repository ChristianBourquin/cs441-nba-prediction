"""Synthetic fixtures only. These scores are NOT project findings or real NBA games."""
import contextlib
import copy
import importlib.util
import io
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from collect import convert_records, response_records
from core import (BASIC, EXTENDED, accuracy_stats, build_features, load_games, read_json,
                  split_rows, validate_config, validate_games, wilson_interval, write_csv, write_json)
from experiment import candidates, finalize, make_model, prepare, tune
from statistics_utils import block_bootstrap_difference, exact_mcnemar, holm_adjust

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    config = read_json(ROOT / "config.json")
    config.update(expected_games_per_season=48, expected_teams=4, expected_games_per_team=24,
                  bootstrap_repetitions=100)
    games = []
    pairs = [(("A", "B"), ("C", "D")), (("A", "C"), ("B", "D")), (("A", "D"), ("B", "C"))]
    for year in (2021, 2022, 2023, 2024):
        season = f"{year}-{str(year+1)[-2:]}"
        for day_index in range(24):
            for match_index, (home, away) in enumerate(pairs[day_index % 3]):
                if (day_index // 3) % 2:
                    home, away = away, home
                home_win = (day_index + match_index + year) % 3 != 0
                games.append({"game_id": f"synthetic-{year}-{day_index:02}-{match_index}",
                              "season": season, "date": (date(year, 10, 1) + timedelta(days=day_index*2)).isoformat(),
                              "home_team": home, "away_team": away,
                              "home_points": 110 + day_index % 7 if home_win else 90 + day_index % 7,
                              "away_points": 100, "source_url": "https://example.invalid/SYNTHETIC-TEST-ONLY"})
    return config, games


class DataTests(unittest.TestCase):
    def setUp(self):
        self.config, self.games = fixture()

    def test_complete_seasons(self):
        self.assertEqual(len(validate_games(self.games, self.config)), 192)

    def test_season_overlap_rejected(self):
        self.config["test_seasons"] = ["2023-24"]
        with self.assertRaises(ValueError): validate_config(self.config)

    def test_nonchronological_split_rejected(self):
        self.config["validation_seasons"], self.config["test_seasons"] = self.config["test_seasons"], self.config["validation_seasons"]
        with self.assertRaises(ValueError): validate_config(self.config)

    def test_duplicate_id_rejected(self):
        self.games[1]["game_id"] = self.games[0]["game_id"]
        with self.assertRaises(ValueError): validate_games(self.games, self.config)

    def test_same_match_different_id_rejected(self):
        row = {**self.games[0], "game_id": "other"}
        with self.assertRaises(ValueError): validate_games(self.games + [row], self.config)

    def test_team_twice_same_date_rejected(self):
        self.games[1]["home_team"] = self.games[0]["home_team"]
        with self.assertRaises(ValueError): validate_games(self.games, self.config)

    def test_missing_game_rejected(self):
        with self.assertRaises(ValueError): validate_games(self.games[:-1], self.config)

    def test_tied_game_rejected(self):
        self.games[0]["home_points"] = self.games[0]["away_points"]
        with self.assertRaises(ValueError): validate_games(self.games, self.config)

    def test_bad_scores_rejected(self):
        for invalid in ("nan", "inf", "100.5", "-2", "0"):
            games = copy.deepcopy(self.games)
            games[0]["home_points"] = invalid
            with self.assertRaises(ValueError): validate_games(games, self.config)

    def test_wrong_season_date_rejected(self):
        self.games[0]["date"] = "2025-10-01"
        with self.assertRaises(ValueError): validate_games(self.games, self.config)

    def test_missing_source_rejected(self):
        self.games[0]["source_url"] = ""
        with self.assertRaises(ValueError): validate_games(self.games, self.config)

    def test_csv_preserves_leading_zero_id(self):
        games = copy.deepcopy(self.games)
        games[0]["game_id"] = "0022100001"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "games.csv"
            write_csv(path, games)
            read = load_games(path, self.config)
        self.assertIn("0022100001", [g["game_id"] for g in read])

    def test_prepare_writes_audited_disjoint_datasets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"core.py").write_bytes((ROOT/"core.py").read_bytes())
            write_json(root/"config.json", self.config)
            write_csv(root/"data/raw/games.csv", self.games)
            with contextlib.redirect_stdout(io.StringIO()): prepare(root)
            audit = read_json(root/"results/data_audit.json")
            self.assertEqual(audit["raw_games"], 192)
            self.assertEqual(audit["game_id_overlap"], 0)
            self.assertEqual(audit["splits"]["test"]["n"], 38)
            self.assertEqual(set(audit["processed_sha256"]), {"train", "validation", "test"})
            self.assertFalse((root/"results/test_metrics.csv").exists())

    def test_missing_manual_verification_rejected(self):
        from experiment import check_manual_audit
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_csv(root/"results/manual_audit.csv", [{"verified_by": "", "verified_date": ""}]*20)
            with self.assertRaises(ValueError): check_manual_audit(root)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.config, self.games = fixture()
        self.rows, self.dropped = build_features(self.games, self.config)

    def test_first_five_games_excluded(self):
        self.assertEqual(len(self.rows), 152)
        self.assertEqual(set(self.dropped.values()), {10})
        self.assertTrue(all(min(r["home_prior_games"], r["away_prior_games"]) >= 5 for r in self.rows))

    def test_history_strictly_precedes_game(self):
        self.assertTrue(all(r["home_history_end"] < r["date"] and r["away_history_end"] < r["date"] for r in self.rows))

    def test_current_result_cannot_change_current_features(self):
        target = self.rows[6]
        altered = copy.deepcopy(self.games)
        game = next(g for g in altered if g["game_id"] == target["game_id"])
        game["home_points"], game["away_points"] = game["away_points"], game["home_points"]
        after, _ = build_features(altered, self.config)
        revised = next(r for r in after if r["game_id"] == target["game_id"])
        self.assertNotEqual(target["home_win"], revised["home_win"])
        self.assertEqual([target[x] for x in EXTENDED], [revised[x] for x in EXTENDED])

    def test_future_results_cannot_change_past_features(self):
        cutoff = self.rows[10]["date"]
        altered = copy.deepcopy(self.games)
        for g in altered:
            if g["date"] >= cutoff:
                g["home_points"], g["away_points"] = g["away_points"], g["home_points"]
        revised, _ = build_features(altered, self.config)
        self.assertEqual([r for r in self.rows if r["date"] < cutoff], [r for r in revised if r["date"] < cutoff])

    def test_season_reset(self):
        only_second = [g for g in self.games if g["season"] == "2022-23"]
        second, _ = build_features(only_second, self.config)
        self.assertEqual(second, [r for r in self.rows if r["season"] == "2022-23"])

    def test_manual_last_five_calculation(self):
        row = self.rows[0]
        team = row["home_team"]
        history = [g for g in self.games if g["season"] == row["season"] and g["date"] < row["date"]
                   and team in (g["home_team"], g["away_team"])]
        pts = [g["home_points"] if g["home_team"] == team else g["away_points"] for g in history]
        opp = [g["away_points"] if g["home_team"] == team else g["home_points"] for g in history]
        self.assertEqual(row["home_points_last5"], sum(pts[-5:])/5)
        self.assertEqual(row["home_margin_avg"], (sum(pts)-sum(opp))/len(pts))
        self.assertEqual(row["home_rest_days"], 1)

    def test_input_order_does_not_matter(self):
        after, _ = build_features(list(reversed(self.games)), self.config)
        self.assertEqual(self.rows, after)

    def test_label_and_scores_not_model_inputs(self):
        self.assertEqual(len(BASIC), 6)
        self.assertEqual(len(EXTENDED), 26)
        self.assertFalse(set(EXTENDED) & {"home_win", "home_points", "away_points", "game_id", "date"})

    def test_disjoint_chronological_splits(self):
        parts = split_rows(self.rows, self.config)
        self.assertEqual([len(parts[k]) for k in ("train", "validation", "test")], [76, 38, 38])


class StatisticsTests(unittest.TestCase):
    def test_accuracy_and_interval(self):
        out = accuracy_stats([0, 1, 1, 0], [0, 1, 0, 0])
        self.assertEqual(out["accuracy"], 0.75)
        self.assertLess(out["wilson_low"], 0.75)
        self.assertGreater(out["wilson_high"], 0.75)

    def test_wilson_boundary(self):
        for correct in (0, 100):
            low, high = wilson_interval(correct, 100)
            self.assertTrue(0 <= low <= high <= 1)

    def test_mcnemar_exact_known_case(self):
        out = exact_mcnemar([1]*10, [1]*10, [0]*10)
        self.assertAlmostEqual(out["mcnemar_p"], 2/1024)

    def test_mcnemar_equal_predictions(self):
        self.assertEqual(exact_mcnemar([0, 1], [0, 1], [0, 1])["mcnemar_p"], 1)

    def test_holm_known_values(self):
        result = holm_adjust([0.04, 0.01, 0.03])
        for actual, expected in zip(result, [0.06, 0.03, 0.06]): self.assertAlmostEqual(actual, expected)

    def test_block_bootstrap_pairing_and_reproducibility(self):
        dates = [(date(2024, 1, 1)+timedelta(days=i//2)).isoformat() for i in range(40)]
        kwargs = dict(dates=dates, y=[1]*40, pred_a=[1]*40, pred_b=[0]*40, repetitions=100)
        out = block_bootstrap_difference(**kwargs)
        self.assertEqual(out, block_bootstrap_difference(**kwargs))
        self.assertEqual(out["block_ci_low"], 1)
        self.assertEqual(out["block_ci_high"], 1)


class CollectionTests(unittest.TestCase):
    def rows(self):
        common = {"GAME_ID": "0022100001", "SEASON_ID": "22021", "GAME_DATE": "2021-10-19"}
        return [{**common, "TEAM_ABBREVIATION": "MIL", "MATCHUP": "MIL vs. BKN", "PTS": 127, "WL": "W"},
                {**common, "TEAM_ABBREVIATION": "BKN", "MATCHUP": "BKN @ MIL", "PTS": 104, "WL": "L"}]

    def test_home_away_merge(self):
        game = convert_records(self.rows(), "2021-22")[0]
        self.assertEqual((game["home_team"], game["away_team"], game["home_points"]), ("MIL", "BKN", 127))

    def test_duplicate_team_rows_rejected(self):
        with self.assertRaises(ValueError): convert_records(self.rows()*2, "2021-22")

    def test_result_disagreement_rejected(self):
        rows = self.rows(); rows[0]["WL"] = "L"
        with self.assertRaises(ValueError): convert_records(rows, "2021-22")

    def test_wrong_season_rejected(self):
        with self.assertRaises(ValueError): convert_records(self.rows(), "2022-23")

    def test_empty_response_rejected(self):
        with self.assertRaises(ValueError): response_records({"resultSets": []})

    def test_grid_has_28_unique_candidates(self):
        grid = candidates()
        self.assertEqual(len(grid), 28)
        self.assertEqual(len({x["candidate_id"] for x in grid}), 28)


ML_AVAILABLE = all(importlib.util.find_spec(x) is not None for x in ("numpy", "pandas", "sklearn", "scipy", "matplotlib"))


@unittest.skipUnless(ML_AVAILABLE, "Install requirements.txt to run ML/integration tests.")
class ModelTests(unittest.TestCase):
    def test_all_families_produce_probabilities(self):
        import numpy as np
        import pandas as pd
        config, games = fixture()
        rows, _ = build_features(games, config)
        data = pd.DataFrame(rows)
        for family in ("logistic", "tree", "forest"):
            spec = next(s for s in candidates() if s["family"] == family)
            model = make_model(spec, config["seed"])
            model.fit(data[BASIC], data["home_win"])
            p = model.predict_proba(data[BASIC])
            self.assertEqual(p.shape, (len(data), 2))
            self.assertTrue(np.allclose(p.sum(axis=1), 1))

    def test_scaler_learns_only_training_rows(self):
        import numpy as np
        import pandas as pd
        config, games = fixture()
        rows, _ = build_features(games, config)
        parts = split_rows(rows, config)
        train, val = pd.DataFrame(parts["train"]), pd.DataFrame(parts["validation"])
        spec = next(s for s in candidates() if s["family"] == "logistic")
        model = make_model(spec, config["seed"])
        model.fit(train[BASIC], train["home_win"])
        self.assertTrue(np.allclose(model.named_steps["scale"].mean_, train[BASIC].mean()))
        original = model.named_steps["scale"].mean_.copy()
        model.predict_proba(val[BASIC] + 10000)
        self.assertTrue(np.array_equal(original, model.named_steps["scale"].mean_))

    def test_full_synthetic_workflow_and_freeze_guard(self):
        import csv
        config, games = fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("core.py", "collect.py", "experiment.py", "statistics_utils.py"):
                (root/name).write_bytes((ROOT/name).read_bytes())
            write_json(root/"config.json", config)
            write_csv(root/"data/raw/games.csv", games)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(root)
                with (root/"results/manual_audit.csv").open(newline="") as handle:
                    audit = list(csv.DictReader(handle))
                for row in audit:
                    row.update(verified_by="SYNTHETIC TEST", verified_date="2026-12-04")
                write_csv(root/"results/manual_audit.csv", audit)
                tune(root)
                self.assertFalse((root/"results/test_metrics.csv").exists())
                finalize(root)
                self.assertEqual(read_json(root/"results/test_evaluation_receipt.json")["status"], "complete")
                metrics_before = (root/"results/test_metrics.csv").read_bytes()
                finalize(root)
                self.assertEqual(metrics_before, (root/"results/test_metrics.csv").read_bytes())
                with self.assertRaises(ValueError): tune(root)
                with self.assertRaises(ValueError): prepare(root)
                with (root/"config.json").open("a") as handle: handle.write(" ")
                with self.assertRaises(ValueError): finalize(root)


if __name__ == "__main__":
    unittest.main()
