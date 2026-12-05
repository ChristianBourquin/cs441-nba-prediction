"""Single entry point: verify bundled data, train, evaluate, and save all outputs."""
import importlib
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    missing = []
    for name in ("numpy", "pandas", "scipy", "sklearn", "matplotlib"):
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise SystemExit("Missing packages: " + ", ".join(missing) +
                         "\nRun: python -m pip install -r requirements.txt")
    from build_data import build_dataset
    from experiment import prepare, tune, finalize, demo
    build_dataset(root)
    if not (root / "results/selection.json").exists():
        print("\n1/3 Preparing features and checking season separation...", flush=True)
        prepare(root)
        print("\n2/3 Training models and selecting settings on validation...", flush=True)
        tune(root)
        with (root / "results/environment-lock.txt").open("w", encoding="utf-8") as handle:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
    print("\n3/3 Evaluating the frozen models on the held-out test season...", flush=True)
    finalize(root)
    print("\nExample prediction:")
    demo(root, None)
    print("\nFINISHED. Open results/test_metrics.csv and results/figures/.")
    print("Use these actual outputs for your report. Do not tune again using test results.")


if __name__ == "__main__":
    main()
