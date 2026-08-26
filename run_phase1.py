"""Run the full Phase 1 pipeline: download -> panel -> universe -> validate.

Usage (from project root):
    pip install -r requirements.txt
    python run_phase1.py
"""
import subprocess
import sys
from pathlib import Path

STEPS = [
    "src.ingest.download_prices",
    "src.ingest.build_panel",
    "src.ingest.select_universe",
    "src.ingest.validate",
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
