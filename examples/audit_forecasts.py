"""Run the original rank audit on three synthetic forecasts without writing user data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(4)
    targets = rng.normal(size=(8, 32))
    forecasts = np.stack([targets + rng.normal(0, 0.1, targets.shape),
                          rng.normal(size=targets.shape), -targets])
    controls = rng.normal(size=(80, 32))
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "forecasts.npz"
        np.savez(data, P=forecasts, Y=targets, C=controls)
        output = subprocess.check_output([
            sys.executable, "-B", str(root / "analysis/ranking/rank_audit.py"),
            str(data), "--sizes", "20", "40", "--draws", "128", "--seed", "42",
            "--alpha", "0.05", "--epsilon", "0.005"
        ], text=True)
    for row in json.loads(output)["rows"]:
        decision = row["refined"]
        print(f"m={row['m']}  selected={decision['selected']}  "
              f"leaders={decision['leaders']}  eligible={decision['eligible']}")


if __name__ == "__main__":
    main()
