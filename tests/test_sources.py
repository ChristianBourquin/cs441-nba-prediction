"""Check the actual bundled source snapshots and the task-specific filtering."""
import csv
import unittest
from pathlib import Path

from build_data import SOURCE_HASHES, convert_source
from core import read_json, sha256, validate_games, build_features, split_rows

ROOT = Path(__file__).resolve().parents[1]


class SourceTests(unittest.TestCase):
    def test_actual_source_hashes_and_complete_seasons(self):
        games = []
        for year, expected in SOURCE_HASHES.items():
            path = ROOT / f"data/source/nba_schedule_{year}.csv"
            self.assertEqual(sha256(path), expected)
            with path.open(newline="", encoding="utf-8") as handle:
                source = list(csv.DictReader(handle))
            rows, excluded = convert_source(source, year)
            self.assertEqual(len(rows), 1230)
            self.assertEqual(len(rows)+sum(excluded.values()), len(source))
            games.extend(rows)
        config = read_json(ROOT/"config.json")
        self.assertEqual(len(validate_games(games, config)), 4920)
        features, _ = build_features(games, config)
        parts = split_rows(features, config)
        self.assertEqual([len(parts[k]) for k in ("train", "validation", "test")], [2303,1149,1152])

    def test_all_star_and_cup_final_excluded_despite_regular_season_type(self):
        with (ROOT/"data/source/nba_schedule_2025.csv").open(newline="", encoding="utf-8") as handle:
            source = list(csv.DictReader(handle))
        kept, excluded = convert_source(source, 2025)
        ids = {g["game_id"] for g in kept}
        for row in source:
            if row["type_abbreviation"] in ("ALLSTAR", "CC"):
                self.assertNotIn(row["game_id"], ids)
        self.assertGreaterEqual(excluded["all_star_or_cup_final"], 4)

    def test_utc_date_does_not_shift_game_day(self):
        with (ROOT/"data/source/nba_schedule_2022.csv").open(newline="", encoding="utf-8") as handle:
            source = list(csv.DictReader(handle))
        game = next(r for r in source if r["game_id"] == "401358774")
        rows, _ = convert_source([game], 2022)
        self.assertEqual(game["date"][:10], "2021-10-20")
        self.assertEqual(rows[0]["date"], "2021-10-19")

    def test_winner_flag_disagreement_rejected(self):
        with (ROOT/"data/source/nba_schedule_2022.csv").open(newline="", encoding="utf-8") as handle:
            source = list(csv.DictReader(handle))
        game = next(r for r in source if r["game_id"] == "401358774")
        game["home_winner"] = "true"
        with self.assertRaises(ValueError): convert_source([game], 2022)


if __name__ == "__main__":
    unittest.main()
