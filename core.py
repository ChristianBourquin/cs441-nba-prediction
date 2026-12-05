"""Data validation and chronological features. Uses only Python's standard library."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, deque
from datetime import date
from pathlib import Path

RAW_COLUMNS = ["game_id", "season", "date", "home_team", "away_team",
               "home_points", "away_points", "source_url"]
TEAM_FEATURES = ["wins", "win_pct", "points_avg", "allowed_avg", "margin_avg",
                 "points_last5", "win_pct_last5", "margin_last5", "rest_days", "elo"]
BASIC = [f"{side}_{name}" for side in ("home", "away")
         for name in ("wins", "points_avg", "points_last5")]
EXTENDED = [f"{side}_{name}" for side in ("home", "away") for name in TEAM_FEATURES]
EXTENDED += [f"diff_{name}" for name in ("win_pct", "margin_avg", "win_pct_last5",
                                       "margin_last5", "rest_days", "elo")]
FEATURE_SETS = {"basic": BASIC, "extended": EXTENDED}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_csv(path, rows, columns=None):
    rows = list(rows)
    require(bool(rows) or columns is not None, "Cannot infer columns from empty rows.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_config(config):
    parts = [config[k] for k in ("train_seasons", "validation_seasons", "test_seasons")]
    require(all(parts), "All three season splits must be nonempty.")
    seasons = sum(parts, [])
    require(len(seasons) == len(set(seasons)), "Season overlap between splits.")
    for season in seasons:
        require(len(season) == 7 and season[4] == "-", f"Bad season: {season}")
        year = int(season[:4])
        require(season == f"{year}-{str(year + 1)[-2:]}", f"Bad season: {season}")
    require(max(parts[0]) < min(parts[1]) and max(parts[1]) < min(parts[2]),
            "Seasons must be chronological: train, then validation, then test.")
    require(config["min_prior_games"] >= 5, "Last-five features need at least five games.")
    require(config["elo_k"] > 0 and config["rest_cap_days"] >= 1, "Invalid feature settings.")
    require(config["bootstrap_repetitions"] >= 100 and config["bootstrap_block_days"] >= 1,
            "Invalid bootstrap settings.")
    return seasons


def load_games(path, config, full_seasons=True):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        require(set(RAW_COLUMNS).issubset(reader.fieldnames or []),
                "Missing CSV columns. Required: " + ", ".join(RAW_COLUMNS))
        rows = list(reader)
    return validate_games(rows, config, full_seasons)


def validate_games(rows, config, full_seasons=True):
    seasons = validate_config(config)
    require(bool(rows), "No games found.")
    games, ids, matches, team_dates = [], set(), set(), set()
    for original in rows:
        row = {k: str(original[k]).strip() for k in RAW_COLUMNS}
        gid, season = row["game_id"], row["season"]
        require(bool(gid) and gid not in ids, f"Duplicate/empty game ID: {gid}")
        require(season in seasons, f"Unexpected season: {season}")
        day = date.fromisoformat(row["date"])
        start = int(season[:4])
        require(date(start, 7, 1) <= day < date(start + 1, 7, 1),
                f"Date outside declared season: {gid}")
        home, away = row["home_team"], row["away_team"]
        require(home and away and home != away, f"Invalid teams: {gid}")
        require(row["source_url"].startswith(("https://", "http://")), f"Missing source URL: {gid}")
        for key in ("home_points", "away_points"):
            value = float(row[key])
            require(math.isfinite(value) and value.is_integer() and value > 0,
                    f"Invalid final score: {gid}, {key}")
            row[key] = int(value)
        require(row["home_points"] != row["away_points"], f"Tied/incomplete game: {gid}")
        match = (row["date"], *sorted((home, away)))
        require(match not in matches, f"Same matchup repeated with another ID: {gid}")
        for team in (home, away):
            key = (row["date"], team)
            require(key not in team_dates, f"Team appears twice on same date: {key}")
            team_dates.add(key)
        ids.add(gid)
        matches.add(match)
        games.append(row)
    require(set(g["season"] for g in games) == set(seasons), "A configured season is missing.")
    if full_seasons:
        for season in seasons:
            subset = [g for g in games if g["season"] == season]
            counts = Counter(t for g in subset for t in (g["home_team"], g["away_team"]))
            require(len(subset) == config["expected_games_per_season"],
                    f"{season}: expected {config['expected_games_per_season']} games, got {len(subset)}. "
                    "Check missing games, playoffs, Cup final, and duplicate exports; do not disable the check.")
            require(len(counts) == config["expected_teams"], f"{season}: wrong number of teams.")
            require(set(counts.values()) == {config["expected_games_per_team"]},
                    f"{season}: team game totals are not all {config['expected_games_per_team']}.")
    return sorted(games, key=lambda x: (x["date"], x["game_id"]))


class TeamState:
    def __init__(self):
        self.games = self.wins = self.points = self.allowed = 0
        self.recent = deque(maxlen=5)
        self.last_date = None
        self.elo = 1500.0

    def snapshot(self, day, rest_cap):
        require(self.games >= 5, "Insufficient history for feature row.")
        require(self.last_date < day, "Current/future game entered feature history.")
        return {
            "wins": self.wins, "win_pct": self.wins / self.games,
            "points_avg": self.points / self.games, "allowed_avg": self.allowed / self.games,
            "margin_avg": (self.points - self.allowed) / self.games,
            "points_last5": sum(p for p, a in self.recent) / 5,
            "win_pct_last5": sum(p > a for p, a in self.recent) / 5,
            "margin_last5": sum(p - a for p, a in self.recent) / 5,
            "rest_days": min(max((day - self.last_date).days - 1, 0), rest_cap),
            "elo": self.elo,
        }

    def update(self, day, points, allowed):
        self.games += 1
        self.wins += int(points > allowed)
        self.points += points
        self.allowed += allowed
        self.recent.append((points, allowed))
        self.last_date = day


def build_features(games, config):
    """Emit a pregame row, THEN update both teams from that game's result."""
    states, rows, dropped = {}, [], Counter()
    for game in sorted(games, key=lambda g: (g["date"], g["game_id"])):
        season, day = game["season"], date.fromisoformat(game["date"])
        home = states.setdefault((season, game["home_team"]), TeamState())
        away = states.setdefault((season, game["away_team"]), TeamState())
        for state in (home, away):
            require(state.last_date is None or state.last_date < day, "Invalid within-team chronology.")
        y = int(game["home_points"] > game["away_points"])
        elo_p = 1 / (1 + 10 ** ((away.elo - home.elo - config["elo_home_advantage"]) / 400))
        if min(home.games, away.games) >= config["min_prior_games"]:
            h = home.snapshot(day, config["rest_cap_days"])
            a = away.snapshot(day, config["rest_cap_days"])
            row = {k: game[k] for k in ("game_id", "season", "date", "home_team", "away_team")}
            row.update({"home_win": y, "home_prior_games": home.games,
                        "away_prior_games": away.games,
                        "home_history_end": home.last_date.isoformat(),
                        "away_history_end": away.last_date.isoformat(), "elo_probability": elo_p})
            row.update({f"home_{k}": v for k, v in h.items()})
            row.update({f"away_{k}": v for k, v in a.items()})
            row.update({k: h[k[5:]] - a[k[5:]] for k in EXTENDED if k.startswith("diff_")})
            require(all(math.isfinite(row[k]) for k in EXTENDED), "Non-finite feature.")
            rows.append(row)
        else:
            dropped[season] += 1
        delta = config["elo_k"] * (y - elo_p)
        home.elo += delta
        away.elo -= delta
        home.update(day, game["home_points"], game["away_points"])
        away.update(day, game["away_points"], game["home_points"])
    return rows, dict(dropped)


def split_rows(rows, config):
    parts = {name: [r for r in rows if r["season"] in config[key]] for name, key in
             (("train", "train_seasons"), ("validation", "validation_seasons"), ("test", "test_seasons"))}
    for name, part in parts.items():
        require(bool(part), f"Empty {name} split.")
        require({r["home_win"] for r in part} == {0, 1}, f"{name} needs both outcome classes.")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not ({r["game_id"] for r in parts[left]} & {r["game_id"] for r in parts[right]}),
                f"Game overlap: {left}/{right}")
        require(max(r["date"] for r in parts[left]) < min(r["date"] for r in parts[right]),
                f"Date overlap: {left}/{right}")
    return parts


def wilson_interval(correct, n):
    require(0 <= correct <= n and n > 0, "Invalid count.")
    z = 1.959963984540054
    p = correct / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def accuracy_stats(y, predictions):
    require(len(y) == len(predictions) and len(y) > 0, "Mismatched/empty predictions.")
    require(set(y) <= {0, 1} and set(predictions) <= {0, 1}, "Expected binary classes.")
    correct = sum(a == b for a, b in zip(y, predictions))
    lo, hi = wilson_interval(correct, len(y))
    return {"n": len(y), "correct": correct, "accuracy": correct / len(y),
            "wilson_low": lo, "wilson_high": hi}
