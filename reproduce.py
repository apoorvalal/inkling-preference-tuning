"""Recompute the paper's estimates in a separate directory using only NumPy."""

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper"
OUT = ROOT / "replication-build" / "paper"


def compare(left, right, name="estimates"):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), name
        for key in left:
            compare(left[key], right[key], name + "." + key)
    elif isinstance(left, list):
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            compare(a, b, f"{name}[{i}]")
    elif isinstance(left, float):
        assert math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-10), name
    else:
        assert left == right, name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        PAPER / "data", OUT / "data", dirs_exist_ok=True, copy_function=shutil.copyfile
    )
    shutil.copyfile(PAPER / "analysis.py", OUT / "analysis.py")
    subprocess.run(
        [sys.executable, "analysis.py"], cwd=OUT, check=True, stdout=subprocess.DEVNULL
    )
    estimates = json.loads((OUT / "estimates.json").read_text())
    compare(json.loads((PAPER / "estimates.json").read_text()), estimates)
    assert estimates["agreement"]["different"] == 1299
    with (
        (PAPER / "answer-checks.csv").open(newline="") as a,
        (OUT / "answer-checks.csv").open(newline="") as b,
    ):
        assert list(csv.reader(a)) == list(csv.reader(b))
    print("All paper estimates and the short-answer audit agree with the archive.")
    print(f"{'Policy':12} {'KL':>7} {'Direction':>12} {'Log loss':>12}")
    for key, v in estimates["pressure"].items():
        if not key.endswith("-equal"):
            print(f"{key:12} {v['kl']:7.3f} {v['direction']:11.1f}% {v['loss']:12.4f}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable replication checks.")
    main()
