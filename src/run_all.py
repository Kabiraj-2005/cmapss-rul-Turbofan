"""Run the whole pipeline in order. From cmapss-rul/:  python src/run_all.py"""
import subprocess
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("data/processed", "outputs/plots", "outputs/models"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

STAGES = ("Stage1.py", "Stage2.py", "Stage3.py", "Stage4.py", "Stage5_pca.py",
          "Stage6_classifiers.py", "Stage7_ann.py", "Stage8_kmeans.py", "Stage9_summary.py")

start = time.time()
for stage in STAGES:
    print(f"\n{'=' * 20} {stage} {'=' * 20}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / stage)], cwd=ROOT, check=True)
print(f"\nAll stages finished in {(time.time() - start) / 60:.1f} min. Results in outputs/.")
