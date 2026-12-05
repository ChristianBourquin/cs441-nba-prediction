"""Collect public NBA team game logs; preserve raw responses and provenance."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from core import RAW_COLUMNS, load_games, read_json, require, sha256, validate_config, write_csv, write_json


def response_records(payload):
    tables = payload.get("resultSets", [])
    require(isinstance(tables, list), "Unexpected NBA response structure.")
    table = next((x for x in tables if x.get("name") == "LeagueGameFinderResults"), None)
    require(table is not None and bool(table.get("rowSet")), "NBA returned no game records.")
    return [dict(zip(table["headers"], values)) for values in table["rowSet"]]


def convert_records(records, season):
    grouped = defaultdict(list)
    expected_season = "2" + season[:4]
    for row in records:
        require(str(row["SEASON_ID"]) == expected_season, "Wrong season/type in NBA response.")
        gid = str(row["GAME_ID"]).zfill(10)
        require(gid.startswith("002"), f"Non-regular-season ID returned: {gid}")
        grouped[gid].append(row)
    games = []
    for gid, pair in grouped.items():
        require(len(pair) == 2, f"{gid}: expected exactly two team rows, found {len(pair)}.")
        home = [x for x in pair if " vs. " in str(x["MATCHUP"])]
        away = [x for x in pair if " @ " in str(x["MATCHUP"])]
        require(len(home) == len(away) == 1, f"{gid}: ambiguous home/away designation.")
        h, a = home[0], away[0]
        require(str(h["GAME_DATE"])[:10] == str(a["GAME_DATE"])[:10], f"{gid}: dates disagree.")
        require(h["MATCHUP"] == f"{h['TEAM_ABBREVIATION']} vs. {a['TEAM_ABBREVIATION']}",
                f"{gid}: home opponent mismatch.")
        require(a["MATCHUP"] == f"{a['TEAM_ABBREVIATION']} @ {h['TEAM_ABBREVIATION']}",
                f"{gid}: away opponent mismatch.")
        hp, ap = float(h["PTS"]), float(a["PTS"])
        require(hp.is_integer() and ap.is_integer() and hp > 0 and ap > 0 and hp != ap,
                f"{gid}: unfinished/invalid score.")
        require(h["WL"] == ("W" if hp > ap else "L") and a["WL"] == ("W" if ap > hp else "L"),
                f"{gid}: result and points disagree.")
        games.append({"game_id": gid, "season": season, "date": str(h["GAME_DATE"])[:10],
                      "home_team": h["TEAM_ABBREVIATION"], "away_team": a["TEAM_ABBREVIATION"],
                      "home_points": int(hp), "away_points": int(ap),
                      "source_url": f"https://www.nba.com/game/{gid}/box-score"})
    return sorted(games, key=lambda x: (x["date"], x["game_id"]))


def collect(root):
    config = read_json(root / "config.json")
    seasons = validate_config(config)
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output = raw_dir / "games.csv"
    require(not output.exists(), "games.csv already exists. Reuse it; preserve raw data instead of overwriting.")
    all_games, sources = [], []
    for season in seasons:
        cache = raw_dir / f"nba_{season}.json"
        receipt = raw_dir / f"nba_{season}_source.json"
        if cache.exists():
            require(receipt.exists(), f"Missing source receipt for {cache.name}; investigate before proceeding.")
            payload, provenance = read_json(cache), read_json(receipt)
            require(provenance["sha256"] == sha256(cache), f"Raw snapshot changed: {cache.name}")
            print(f"Reusing {cache.name}", flush=True)
        else:
            from nba_api.stats.endpoints import leaguegamefinder
            params = {"player_or_team_abbreviation": "T", "league_id_nullable": "00",
                      "season_nullable": season, "season_type_nullable": "Regular Season"}
            payload = None
            for attempt in range(3):
                try:
                    print(f"Collecting {season}, attempt {attempt + 1}/3...", flush=True)
                    endpoint = leaguegamefinder.LeagueGameFinder(**params, timeout=30)
                    payload = endpoint.get_dict()
                    convert_records(response_records(payload), season)
                    break
                except Exception as exc:
                    print(f"Request failed: {type(exc).__name__}: {exc}", flush=True)
                    if attempt == 2:
                        raise RuntimeError("NBA Stats unavailable. See the guide's collection fallback. "
                                           "Do not replace the test set with an ML dataset.") from exc
                    time.sleep(3 * (attempt + 1))
            write_json(cache, payload)
            provenance = {"source": "https://stats.nba.com/stats/leaguegamefinder", "parameters": params,
                          "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                          "file": cache.name, "sha256": sha256(cache)}
            write_json(receipt, provenance)
            time.sleep(2)
        games = convert_records(response_records(payload), season)
        print(f"{season}: {len(games)} unique games", flush=True)
        all_games.extend(games)
        sources.append(provenance)
    # Validate in memory before publishing the final combined CSV.
    from core import validate_games
    all_games = validate_games(all_games, config)
    write_csv(output, all_games, RAW_COLUMNS)
    load_games(output, config)
    write_json(raw_dir / "collection_manifest.json", {"sources": sources, "games_sha256": sha256(output)})
    print(f"Saved {len(all_games)} games to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    collect(args.root.resolve())
