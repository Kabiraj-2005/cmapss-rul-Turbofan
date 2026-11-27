"""Run the whole pipeline in order. From cmapss-rul/:  python src/run_all.py"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("data/processed", "outputs/plots", "outputs/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

for stage in ("Stage1.py", "Stage2.py", "Stage3.py", "Stage4.py"):
    print(f"\n{'=' * 20} {stage} {'=' * 20}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / stage)], cwd=ROOT, check=True)
print("\nAll stages finished. Results in outputs/.")
