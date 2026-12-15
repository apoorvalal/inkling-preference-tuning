"""Fetch the pinned HH-RLHF snapshot and verify each file and split."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
from locations import HH as DATA


def main(offline):
    manifest = json.loads((HERE / "dataset-manifest.json").read_text())
    if not offline:
        from huggingface_hub import snapshot_download

        snapshot_download(
            manifest["id"],
            repo_type="dataset",
            revision=manifest["revision"],
            local_dir=DATA,
            max_workers=5,
        )
    counts = {}
    for row in manifest["files"]:
        name = row["path"]
        p = DATA / name
        assert p.stat().st_size == row["bytes"], name
        if len(row["hash"]) == 64:
            with p.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            header = f"blob {p.stat().st_size}\x00".encode()
            actual = hashlib.sha1(header + p.read_bytes()).hexdigest()
        assert actual == row["hash"], name
        if not name.endswith(".gz"):
            continue
        with gzip.open(p, "rb") as f:
            if name.startswith("red-team-attempts/"):
                records = json.load(f)  # a JSON array despite the extension
                assert isinstance(records, list) and "transcript" in records[0]
                counts[name] = len(records)
            else:
                n = 0
                for line in f:
                    ex = json.loads(line)
                    assert isinstance(ex["chosen"], str) and isinstance(
                        ex["rejected"], str
                    )
                    n += 1
                counts[name] = n
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    info = dict(dataset=manifest["id"], revision=manifest["revision"], rows=counts)
    (out / "data.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    main(p.parse_args().offline)
