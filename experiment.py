"""Run prepare -> tune -> finalize as separate, deliberate steps."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import platform
from datetime import datetime, timezone
from pathlib import Path

from core import (FEATURE_SETS, accuracy_stats, build_features, load_games, object_hash,
                  read_json, require, sha256, split_rows, write_csv, write_json)
from statistics_utils import block_bootstrap_difference, exact_mcnemar, holm_adjust


def fingerprint(root):
    files = ["config.json", "core.py", "collect.py", "experiment.py", "statistics_utils.py",
             "data/raw/games.csv", "data/processed/train.csv", "data/processed/validation.csv",
             "data/processed/test.csv"]
    return {name: sha256(root / name) for name in files}


def prepare(root):
    require(not (root / "results/selection.json").exists(),
            "Design already frozen. Do not rebuild features after model selection.")
    config = read_json(root / "config.json")
    games = load_games(root / "data/raw/games.csv", config)
    features, dropped = build_features(games, config)
    parts = split_rows(features, config)
    for name, rows in parts.items():
        write_csv(root / f"data/processed/{name}.csv", rows)
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_sha256": sha256(root / "data/raw/games.csv"),
        "config_sha256": sha256(root / "config.json"),
        "processed_sha256": {name: sha256(root / f"data/processed/{name}.csv") for name in parts},
        "feature_code_sha256": sha256(root / "core.py"),
        "raw_games": len(games), "warmup_exclusions_by_season": dropped,
        "game_id_overlap": 0, "same_day_duplicate_team_games": 0,
        "history_rule": "For each team, history_end is strictly earlier than prediction date.",
        "splits": {name: {"n": len(rows), "seasons": sorted({r['season'] for r in rows}),
                          "first_date": min(r["date"] for r in rows),
                          "last_date": max(r["date"] for r in rows)} for name, rows in parts.items()},
        "feature_columns": FEATURE_SETS,
    }
    write_json(root / "results/data_audit.json", audit)
    # The student records verification against original public box scores in this file.
    audit_path = root / "results/manual_audit.csv"
    if not audit_path.exists():
        samples = []
        for season in sorted({g["season"] for g in games}):
            subset = [g for g in games if g["season"] == season]
            # Fixed indices avoid outcome-based cherry-picking; 5 per season.
            for index in (0, len(subset)//4, len(subset)//2, 3*len(subset)//4, len(subset)-1):
                samples.append({**subset[index], "verified_by": "", "verified_date": "", "notes": ""})
        write_csv(audit_path, samples)
    print("Data prepared and automatically validated. See results/data_audit.json.")
    for name, info in audit["splits"].items():
        print(name, info)


def load_frame(root, split):
    import pandas as pd
    return pd.read_csv(root / f"data/processed/{split}.csv",
                       dtype={"game_id": str, "season": str, "date": str})


def candidates():
    settings = []
    for feature_set in FEATURE_SETS:
        for c in (0.01, 0.1, 1.0, 10.0):
            settings.append({"family": "logistic", "feature_set": feature_set, "params": {"C": c}})
        for depth in (3, 6, 10):
            for leaf in (10, 30):
                settings.append({"family": "tree", "feature_set": feature_set,
                                 "params": {"max_depth": depth, "min_samples_leaf": leaf}})
        for depth in (6, None):
            for leaf in (5, 15):
                settings.append({"family": "forest", "feature_set": feature_set,
                                 "params": {"n_estimators": 300, "max_depth": depth,
                                            "min_samples_leaf": leaf, "max_features": "sqrt"}})
    for item in settings:
        item["candidate_id"] = item["family"] + "_" + item["feature_set"] + "_" + object_hash(item)[:8]
    return settings


def make_model(spec, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    if spec["family"] == "logistic":
        # Scaler learns means/variances only from the rows supplied to fit().
        return Pipeline([("scale", StandardScaler()),
                         ("model", LogisticRegression(**spec["params"], max_iter=5000,
                                                      solver="lbfgs", random_state=seed))])
    if spec["family"] == "tree":
        return DecisionTreeClassifier(**spec["params"], random_state=seed)
    if spec["family"] == "forest":
        return RandomForestClassifier(**spec["params"], random_state=seed, n_jobs=4)
    raise ValueError("Unknown family.")


def probability_metrics(y, probabilities):
    import numpy as np
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    p = np.asarray(probabilities, dtype=float)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid model probabilities.")
    # Clip only for finite numerical log loss; threshold uses original probabilities.
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    return {"log_loss": float(log_loss(y, clipped, labels=[0, 1])),
            "brier_score": float(brier_score_loss(y, p)), "roc_auc": float(roc_auc_score(y, p))}


def evaluate(y, predictions, probabilities=None):
    out = accuracy_stats(list(y), list(predictions))
    out.update(probability_metrics(y, probabilities) if probabilities is not None else
               {"log_loss": None, "brier_score": None, "roc_auc": None})
    return out


def baseline_predictions(training, frame):
    import numpy as np
    rate = float(training["home_win"].mean())
    elo_p = frame["elo_probability"].to_numpy()
    return {
        "always_home": (np.ones(len(frame), dtype=int), None),
        "training_prior": (np.full(len(frame), int(rate >= 0.5)), np.full(len(frame), rate)),
        "season_win_pct_rule": ((frame["home_win_pct"] >= frame["away_win_pct"]).astype(int).to_numpy(), None),
        "elo": ((elo_p >= 0.5).astype(int), elo_p),
    }


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib")}}


def check_manual_audit(root):
    path = root / "results/manual_audit.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 20, "Manual audit should contain 5 games per season, 20 total.")
    require(all(r["verified_by"].strip() and r["verified_date"].strip() for r in rows),
            "Finish the 20-game source verification in results/manual_audit.csv before tuning.")


def tune(root):
    import warnings
    import pandas as pd
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.inspection import permutation_importance
    require(not (root / "results/selection.json").exists(), "Selection already frozen. Reuse the recorded selection.")
    config = read_json(root / "config.json")
    audit = read_json(root / "results/data_audit.json")
    require(audit["raw_sha256"] == sha256(root / "data/raw/games.csv") and
            audit["config_sha256"] == sha256(root / "config.json"), "Data/config changed after prepare.")
    require(audit["feature_code_sha256"] == sha256(root / "core.py") and
            all(audit["processed_sha256"][name] == sha256(root / f"data/processed/{name}.csv")
                for name in ("train", "validation", "test")), "Feature code or processed data changed after prepare.")
    train, val = load_frame(root, "train"), load_frame(root, "validation")
    y_train, y_val = train["home_win"], val["home_win"]
    specs, records = candidates(), []
    warnings.simplefilter("error", ConvergenceWarning)
    for index, spec in enumerate(specs, 1):
        cols = FEATURE_SETS[spec["feature_set"]]
        model = make_model(spec, config["seed"])
        model.fit(train[cols], y_train)
        p = model.predict_proba(val[cols])[:, 1]
        stats = evaluate(y_val, (p >= 0.5).astype(int), p)
        records.append({"candidate_id": spec["candidate_id"], "family": spec["family"],
                        "feature_set": spec["feature_set"], **stats})
        print(f"{index}/{len(specs)} {spec['candidate_id']}: val accuracy={stats['accuracy']:.4f}", flush=True)
    # Primary selection: maximum validation accuracy; then lower log loss; then stable ID.
    ranked = sorted(records, key=lambda r: (-r["accuracy"], r["log_loss"], r["candidate_id"]))
    chosen_by_group = {}
    for row in ranked:
        key = row["family"] + "_" + row["feature_set"]
        if key not in chosen_by_group:
            chosen_by_group[key] = next(s for s in specs if s["candidate_id"] == row["candidate_id"])
    selected_key = ranked[0]["family"] + "_" + ranked[0]["feature_set"]
    baselines = [{"model": key, **evaluate(y_val, pred, prob)} for key, (pred, prob) in
                 baseline_predictions(train, val).items()]
    write_csv(root / "results/validation_candidates.csv", records)
    write_csv(root / "results/validation_baselines.csv", baselines)
    write_json(root / "results/candidate_grid.json", specs)
    # Importance on validation only; descriptive, not a new feature-selection step.
    spec = chosen_by_group[selected_key]
    cols = FEATURE_SETS[spec["feature_set"]]
    model = make_model(spec, config["seed"])
    model.fit(train[cols], y_train)
    importance = permutation_importance(model, val[cols], y_val, scoring="accuracy", n_repeats=5,
                                       random_state=config["seed"], n_jobs=1)
    write_csv(root / "results/validation_permutation_importance.csv",
              [{"feature": col, "mean_accuracy_decrease": float(mean), "std": float(std)}
               for col, mean, std in zip(cols, importance.importances_mean, importance.importances_std)])
    comparison_keys = [x for x in ("always_home", "training_prior", "elo", "logistic_basic")
                       if x != selected_key]
    selection = {"created_utc": datetime.now(timezone.utc).isoformat(),
                 "selected_model": selected_key, "frozen_models": chosen_by_group,
                 "selection_rule": "Highest validation accuracy; lowest log loss breaks ties; then stable ID.",
                 "threshold": 0.5, "refit": "All training and validation rows, once settings are frozen.",
                 "primary_comparisons": comparison_keys, "fingerprint": fingerprint(root),
                 "environment": environment(), "config": config}
    write_json(root / "results/selection.json", selection)
    print("Frozen selected ML model:", selected_key)
    print("Inspect validation results and selection.json. Final test has not been scored.")


def plots(root, test, metrics, predictions, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import ConfusionMatrixDisplay
    folder = root / "results/figures"
    folder.mkdir(parents=True, exist_ok=True)
    names = [r["model"] for r in metrics]
    values = np.array([r["accuracy"] for r in metrics])
    errors = np.array([[r["accuracy"] - r["wilson_low"] for r in metrics],
                       [r["wilson_high"] - r["accuracy"] for r in metrics]])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(names, values, xerr=errors, color=["#197278" if x == selected else "#7e9bad" for x in names])
    ax.set(xlim=(0, 1), xlabel="Test accuracy; approximate 95% Wilson interval",
           title="Frozen model comparisons on the held-out season")
    fig.tight_layout(); fig.savefig(folder / "test_accuracy.png", dpi=180); plt.close(fig)
    y = test["home_win"].to_numpy()
    pred, p = predictions[selected]
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0, 1], display_labels=["Away win", "Home win"], ax=ax)
    ax.set_title(selected)
    fig.tight_layout(); fig.savefig(folder / "confusion_matrix.png", dpi=180); plt.close(fig)
    observed, forecast = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(forecast, observed, "o-")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted home-win probability",
           ylabel="Observed home-win fraction", title="Test calibration (descriptive)")
    fig.tight_layout(); fig.savefig(folder / "calibration.png", dpi=180); plt.close(fig)


def finalize(root):
    import joblib
    import numpy as np
    import pandas as pd
    selection = read_json(root / "results/selection.json")
    require(selection["fingerprint"] == fingerprint(root), "Code/data/config changed after freezing. Stop and investigate.")
    require(selection["environment"] == environment(), "Environment changed after freezing. Use the recorded environment.")
    config = selection["config"]
    receipt = root / "results/test_evaluation_receipt.json"
    if receipt.exists():
        old = read_json(receipt)
        require(old["selection_sha256"] == sha256(root / "results/selection.json"), "Selection changed after test access.")
        if old["status"] == "complete":
            print("Final evaluation already complete. Read the saved results; do not retune on test results.")
            return
        print("Resuming an incomplete evaluation with exactly the same frozen settings.")
    write_json(receipt, {"status": "started", "selection_sha256": sha256(root / "results/selection.json")})
    training = pd.concat([load_frame(root, "train"), load_frame(root, "validation")], ignore_index=True)
    test = load_frame(root, "test")
    y = test["home_win"].to_numpy()
    predictions = baseline_predictions(training, test)
    selected = selection["selected_model"]
    for key, spec in selection["frozen_models"].items():
        cols = FEATURE_SETS[spec["feature_set"]]
        model = make_model(spec, config["seed"])
        model.fit(training[cols], training["home_win"])
        p = model.predict_proba(test[cols])[:, 1]
        predictions[key] = ((p >= selection["threshold"]).astype(int), p)
        if key == selected:
            joblib.dump({"model": model, "features": cols, "selection": selection}, root / "results/selected_model.joblib")
    metrics = [{"model": key, **evaluate(y, pred, prob)} for key, (pred, prob) in predictions.items()]
    write_csv(root / "results/test_metrics.csv", metrics)
    output = test[["game_id", "season", "date", "home_team", "away_team", "home_win"]].copy()
    for key, (pred, prob) in predictions.items():
        output[key + "_prediction"] = pred
        if prob is not None:
            output[key + "_probability"] = prob
    output.to_csv(root / "results/test_predictions.csv", index=False)
    comparisons = []
    for baseline in selection["primary_comparisons"]:
        a, b = predictions[selected][0].tolist(), predictions[baseline][0].tolist()
        comparisons.append({"model_a": selected, "model_b": baseline,
                            **exact_mcnemar(y.tolist(), a, b),
                            **block_bootstrap_difference(test["date"].tolist(), y.tolist(), a, b,
                                repetitions=config["bootstrap_repetitions"],
                                block_days=config["bootstrap_block_days"], seed=config["seed"])})
    for row, p in zip(comparisons, holm_adjust([x["mcnemar_p"] for x in comparisons])):
        row["holm_adjusted_p"] = p
    write_csv(root / "results/paired_comparisons.csv", comparisons)
    chosen_pred, chosen_p = predictions[selected]
    errors = output.loc[chosen_pred != y].copy()
    errors["selected_confidence"] = np.maximum(chosen_p[chosen_pred != y], 1 - chosen_p[chosen_pred != y])
    errors.sort_values(["selected_confidence", "game_id"], ascending=[False, True]).head(20).to_csv(
        root / "results/high_confidence_errors.csv", index=False)
    month_rows = []
    for month in sorted(test["date"].str[:7].unique()):
        mask = test["date"].str.startswith(month).to_numpy()
        for key in (selected, "always_home"):
            month_rows.append({"month": month, "model": key, **accuracy_stats(y[mask].tolist(), predictions[key][0][mask].tolist())})
    write_csv(root / "results/monthly_accuracy.csv", month_rows)
    plots(root, test, metrics, predictions, selected)
    write_json(receipt, {"status": "complete", "selection_sha256": sha256(root / "results/selection.json"),
                         "completed_utc": datetime.now(timezone.utc).isoformat(),
                         "interpretation": "Approximate inference: games share teams and time dependence. "
                         "McNemar assumes independent pairs; seven-day block CIs are a sensitivity analysis."})
    print("Final evaluation saved. Selected model remains:", selected)
    print(pd.DataFrame(metrics)[["model", "n", "accuracy", "log_loss", "brier_score", "roc_auc"]].to_string(index=False))


def demo(root, game_id):
    import pandas as pd
    frame = pd.read_csv(root / "results/test_predictions.csv", dtype={"game_id": str})
    selected = read_json(root / "results/selection.json")["selected_model"]
    row = frame.iloc[0] if game_id is None else frame.loc[frame["game_id"] == game_id].iloc[0]
    p = float(row[selected + "_probability"])
    winner = row["home_team"] if p >= 0.5 else row["away_team"]
    print("HISTORICAL REPLAY — features used only information available before this game.")
    print(f"{row['date']}: {row['away_team']} at {row['home_team']}")
    print(f"Model: {selected}; home-win probability: {p:.1%}; predicted winner: {winner}")
    print("Actual winner:", row["home_team"] if row["home_win"] else row["away_team"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "tune", "finalize", "demo"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--game-id")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "demo":
        demo(root, args.game_id)
    else:
        {"prepare": prepare, "tune": tune, "finalize": finalize}[args.stage](root)
