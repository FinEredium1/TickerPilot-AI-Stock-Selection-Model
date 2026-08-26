"""Run Phase 2: features -> walk-forward ridge baseline -> IC report.

Usage (from project root):  python run_phase2.py
"""
import subprocess
import sys
from pathlib import Path

STEPS = [
    "src.ingest.validate",  # never allow Phase 2 to bypass a failed Phase 1 gate
    "src.features.build_features",
    "src.models.baseline",
]
CODE_ROOT = Path(__file__).resolve().parent


def main() -> None:
    for mod in STEPS:
        print(f"\n=== {mod} ===", flush=True)
        result = subprocess.run([sys.executable, "-m", mod], cwd=CODE_ROOT, check=False)
        if result.returncode != 0:
            raise SystemExit(f"{mod} failed (exit {result.returncode})")


if __name__ == "__main__":
    main()
