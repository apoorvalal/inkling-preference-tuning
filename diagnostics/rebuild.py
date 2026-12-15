"""Recompute the paired bootstrap from the published numeric prefix estimates."""

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(
    0, str(ROOT.parent / "training/preference-comparison/stopping-effect/kl-path")
)
from stats import compute, save


def read(file):
    with (ROOT / file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check(expected, actual, keys):
    def key(row):
        return tuple(str(row[name]) for name in keys)

    lookup = {key(row): row for row in expected}
    assert len(expected) == len(actual) == len(lookup)
    for row in actual:
        ref = lookup.pop(key(row))
        for name, value in row.items():
            if isinstance(value, str):
                assert ref[name] == value, (key(row), name)
            else:
                assert math.isclose(float(ref[name]), value, abs_tol=1e-10), (
                    key(row),
                    name,
                )
    assert not lookup


def main():
    # From correlations.csv we take only the checkpoint metadata (including KL).
    # The ranks and bootstrap draws use the prefix-level file exclusively.
    original = read("correlations.csv")
    meta = {}
    for row in original:
        meta[row["tag"]] = dict(
            family=row["policy"],
            stage=row["source"],
            step=int(row["step"]),
            kl=float(row["kl"]),
        )
    states = [None] * 180
    obs = []
    horizons = [4, 8, 16]
    for row in read("prefix-effects.csv"):
        i = int(row["prefix"])
        state = {"id": int(row["question"]), "origin": row["origin"]}
        assert states[i] in (None, state)
        states[i] = state
        tau = {
            str(h): {m: float(row[f"tau_{h}_{m}"]) for m in ("4k", "104k")}
            for h in horizons
        }
        obs.append(dict(policy=row["tag"], state=i, p=float(row["p"]), tau=tau))
    assert len(meta) == 60 and len(obs) == 10800
    corr, paired = compute(
        dict(points=meta, states=states),
        dict(rows=obs, horizons=horizons),
        {},
        export_prefixes=False,
    )
    check(original, corr, ("tag", "rm", "horizon", "origin"))
    check(
        read("paired.csv"),
        paired,
        ("comparison", "left", "right", "rm", "horizon", "origin"),
    )
    out = ROOT.parent / "replication-build" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    save("correlations.csv", corr, out)
    save("paired.csv", paired, out)
    print(
        "All rank correlations, contrasts and paired intervals agree with the archived estimates."
    )


if __name__ == "__main__":
    main()
