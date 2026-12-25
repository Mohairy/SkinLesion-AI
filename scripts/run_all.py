"""Run the whole shared data work, from the original photos to the final split.

python -m scripts.run_all

It takes about 15 minutes. It stops at the first error.
"""
import os
import subprocess
import sys

STEPS = [
    ["scripts.prepare_images"],
    ["scripts.find_same_lesions"],
    ["scripts.make_splits"],
    ["scripts.check_leakage"],
]

if __name__ == "__main__":
    if os.path.exists("data/manifest.csv"):
        raise SystemExit("The final split already exists (data/manifest.csv). Nothing was changed.")
    for step in STEPS:
        print("\n=== " + " ".join(step), flush=True)
        subprocess.run([sys.executable, "-m"] + step, check=True)
    print("\nALL DONE")
