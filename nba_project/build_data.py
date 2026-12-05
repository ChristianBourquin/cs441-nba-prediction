"""Reproduce the cleaned scores from the four included ESPN schedule snapshots."""
import csv
from collections import Counter
from pathlib import Path

from core import RAW_COLUMNS, read_json, require, sha256, validate_games, write_csv, write_json

SOURCE_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/"
SOURCE_HASHES = {
    2022: "8cd13a11b16aa49f26e766e7af1d674aecb96ef427bfe1655740b7fd252b24ed",
    2023: "71aad62f4c082455ba7659b5cc900745a72b113b85bc22727ac04a603a9b5dca",
    2024: "ae89a6e51dec1817b41e457d02ffc4cfc26d25b411d318906c1ec5f39a6c5527",
    2025: "a7a5b6607a256c84a324f819e4461248bdff90a78b1ddb675a5a117a9a94e74f",
}


def convert_source(rows, end_year):
    games, excluded = [], Counter()
    season = f"{end_year-1}-{str(end_year)[-2:]}"
    for row in rows:
        require(int(row["season"]) == end_year, "Source file contains an unexpected season.")
        # In this source even All-Star games and Cup finals can have season_type=2.
        if row["season_type"] != "2":
            excluded["postseason_or_play_in"] += 1
            continue
        if row["type_abbreviation"] != "STD":
            excluded["all_star_or_cup_final"] += 1
            continue
        if row["status_type_completed"].lower() != "true" or row["status_type_name"] != "STATUS_FINAL":
            excluded["uncompleted_or_postponed_entry"] += 1
            continue
        hp, ap = int(row["home_score"]), int(row["away_score"])
        require((row["home_winner"].lower() == "true") == (hp > ap), "Winner flag disagrees with score.")
        require((row["away_winner"].lower() == "true") == (ap > hp), "Away winner flag disagrees with score.")
        gid = row["game_id"]
        require(gid == row["id"], "Source game identifiers disagree.")
        games.append({"game_id": gid, "season": season, "date": row["game_date"],
                      "home_team": row["home_abbreviation"], "away_team": row["away_abbreviation"],
                      "home_points": hp, "away_points": ap,
                      "source_url": f"https://www.espn.com/nba/boxscore/_/gameId/{gid}"})
    return games, dict(excluded)


def build_dataset(root):
    all_games, sources = [], []
    for year, expected_hash in SOURCE_HASHES.items():
        path = root / f"data/source/nba_schedule_{year}.csv"
        require(path.exists(), f"Missing bundled source file: {path.name}. Extract the entire ZIP.")
        require(sha256(path) == expected_hash, f"Bundled source checksum mismatch: {path.name}.")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        games, excluded = convert_source(rows, year)
        all_games.extend(games)
        sources.append({"filename": path.name, "url": SOURCE_URL + path.name,
                        "sha256": expected_hash, "source_records": len(rows),
                        "retained_regular_season_games": len(games), "excluded": excluded})
    config = read_json(root / "config.json")
    all_games = validate_games(all_games, config)
    output = root / "data/raw/games.csv"
    write_csv(output, all_games, RAW_COLUMNS)
    for season in sorted({g["season"] for g in all_games}):
        write_csv(root / f"data/raw/games_{season}.csv", [g for g in all_games if g["season"] == season], RAW_COLUMNS)
    write_json(root / "data/source_manifest.json", {
        "origin": "ESPN NBA game schedules, distributed by SportsDataverse/hoopR",
        "collection": "Downloaded from the public SportsDataverse release; original source CSVs included.",
        "retrieval_date_client_timezone": "2026-12-04",
        "date_convention": "Source game_date (US Eastern game date), not the UTC timestamp's calendar date.",
        "sources": sources, "clean_games": len(all_games), "games_sha256": sha256(output),
        "ml_task": "Home-win label and pregame features are constructed by this project, not supplied by a benchmark.",
    })
    print(f"Dataset ready: {len(all_games)} actual regular-season games, four complete seasons.")
    return all_games


if __name__ == "__main__":
    build_dataset(Path(__file__).resolve().parent)
