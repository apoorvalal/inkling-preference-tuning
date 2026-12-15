"""Collect paired on-policy trajectories on XPU and optimize each policy on CUDA."""

import json
import os
import subprocess
import time

import torch

from design import CACHE, HERE, OUT, ROUNDS, SEED, dump, read, rows
from direct import adapter
from generate import draw_batch, frozen

KEYS = ("ppo", "ppo_full")


def main():
    start = time.monotonic()
    design = read(OUT / "design.json")
    d = rows()
    base, head = frozen()
    print("Loaded Inkling", torch.xpu.get_device_name(), flush=True)
    server = None
    chunk = int(os.environ.get("DRAW_CHUNK", "128"))
    assert chunk in (64, 128)
    try:
        for step, ids in enumerate(design["ppo_blocks"], 1):
            if all((OUT / f"{key}-{step}.json").exists() for key in KEYS):
                continue
            prompts = [d[i] for i in ids]
            for key in KEYS:
                actor = adapter(device="xpu")
                if step > 1:
                    state = torch.load(
                        CACHE / f"{key}-{step - 1}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    actor.load_state_dict(state["actor"])
                if step > 1 or key == KEYS[0]:
                    replies = draw_batch(
                        base, head, actor, prompts, SEED + 500 * step, True, chunk=chunk
                    )
                # Both policies are exactly identical at initialization. Reuse the first draw.
                torch.save(replies, CACHE / f"{key}-rollout.pt")
                print(
                    f"draw {step} {key} {sum(len(s['actions']) for s in replies)} actions peak={torch.xpu.max_memory_allocated() / 2**30:.2f} GiB"
                )
            if server is None:
                env = os.environ.copy()
                for k in (
                    "ZE_ENABLE_ALT_DRIVERS",
                    "LD_LIBRARY_PATH",
                    "TRITON_DEFAULT_BACKEND",
                    "VIRTUAL_ENV",
                ):
                    env.pop(k, None)
                exe = env.get("CUDA_PYTHON", "python3")
                server = subprocess.Popen(
                    [exe, "-u", str(HERE / "ppo_worker.py")],
                    text=True,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            server.stdin.write(f"{step}\n")
            server.stdin.flush()
            response = server.stdout.readline()
            if not response:
                raise RuntimeError("CUDA worker exited during policy update")
            answer = json.loads(response)
            print(
                f"round {step}/{ROUNDS} elapsed={time.monotonic() - start:.1f}s {answer}",
                flush=True,
            )
    finally:
        if server is not None:
            server.stdin.close()
            assert server.wait() == 0
    dump(
        OUT / "ppo-train.json",
        {
            "rounds": ROUNDS,
            "chunk": chunk,
            "steps_per_round": 4,
            "seconds": time.monotonic() - start,
            "device": torch.xpu.get_device_name(),
            "peak_gib": torch.xpu.max_memory_allocated() / 2**30,
        },
    )


if __name__ == "__main__":
    main()
