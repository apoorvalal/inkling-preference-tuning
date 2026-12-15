"""Select checkpoints on KL alone. The horizontal axis always uses the full calibration sample."""

import os

import torch
from design import OUT, dump, read, sha
from safetensors.torch import load_model
from supervised import Adapter

from replay import ARMS, PREV, ROOT, WEI, distance, path, setup

PPO = ["ppo4k", "ppo104k"]


def relative(f):
    return os.path.relpath(f, ROOT)


@torch.inference_mode()
def main():
    p = read(ROOT.parent / "panel.json")
    manifest = read(PREV / "frozen.json")
    assert p["manifest"] == sha(PREV / "frozen.json")
    assert p["source"] == sha(ROOT.parent.parent / "shift-check" / "sft.json")
    ref, w, cal, _, _ = setup()
    points = {}

    def record(key, family, stage, step, file, kl, digest):
        assert digest is None or sha(file) == digest
        points[key] = {
            "family": family,
            "stage": stage,
            "step": step,
            "file": relative(file) if file else None,
            "kl": kl,
            "sha256": digest,
        }
        print(key, stage, step, round(kl, 5), flush=True)

    for tag, m in manifest["policies"].items():
        family = m["arm"]
        stage = {"control": "control", "hard": "endpoint", "equal": "interpolation"}[
            m["kind"]
        ]
        n = m["step"]
        record(
            tag,
            family,
            stage,
            n * 128 if family in ARMS else n,
            path(tag, n) if m["file"] else None,
            m["calibration_kl"],
            m["sha256"],
        )
    record("check", "sft", "repeat", 0, path("sft", 0), 0.0, points["sft"]["sha256"])
    for a in PPO:
        for j in [8, 12, 16, 20, 24, 28]:
            f = path(a, j)
            if j == 8:
                oldkey = {"ppo4k": "ppo", "ppo104k": "ppo_full"}[a]
                old = OUT / (oldkey + "-raw.safetensors")
                assert sha(f) == sha(old)
                v = read(OUT / "distances.json")["raw"][oldkey]
                sig = sha(f)
            else:
                log = read(PREV / f"{a}-{j}.json")
                v, sig = log["calibration_kl"], log["sha256"]
            record(f"{a}-b{j}", a, "saved", j, f, v, sig)
    for a in ARMS:
        valid = read(ROOT / (a + "-epoch.json"))
        assert (
            valid["identical"]
            and valid["loss_error"] == 0.0
            and valid["sha256"] == valid["replay_sha256"]
        )
        screen = read(ROOT / (a + "-screen.json"))
        assert screen[-1][0] == 128
        targets = [0.055, 0.14, 0.25, 0.34, 0.43, 0.53, 0.76]
        if a == "dpo4k":
            targets.extend([1.0, 1.4, 1.9, 2.5])
        steps = sorted(
            (
                {min(screen, key=lambda x: abs(x[1] - v))[0] for v in targets}
                | ({68, 94, 106} if a == "dpo4k" else set())
            )
            - {128}
        )
        print(a, "early steps", steps)
        for j in steps:
            f = WEI / f"{a}-{j:03}.safetensors"
            actor = Adapter()
            load_model(actor, str(f), strict=True)
            v = distance(actor.cuda().eval(), ref, w, cal)
            record(f"{a}-u{j}", a, "replayed", j, f, v, sha(f))
        for j in [1, 2, 3]:
            log = read(PREV / f"{a}-{j}.json")
            record(
                f"{a}-e{j}",
                a,
                "saved",
                128 * j,
                path(a, j),
                log["calibration_kl"],
                log["sha256"],
            )
    p["points"] = points
    p["policies"] = [
        k for k, r in points.items() if r["stage"] in ("saved", "replayed", "repeat")
    ]
    p["original_panel"] = sha(ROOT.parent / "panel.json")
    p["calibration_n"] = len(cal)
    print(len(p["policies"]), "adapters to draw")
    if (ROOT / "panel.json").exists():
        assert p == read(ROOT / "panel.json")
    else:
        dump(ROOT / "panel.json", p)


if __name__ == "__main__":
    main()
