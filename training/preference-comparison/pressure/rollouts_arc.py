"""Resume both PPO policies on the B60. CUDA consumes requests as they arrive."""

import time

import torch
from design import dump, read, rows
from generate import draw_batch, frozen

from settings import CACHE, INITIAL, LAST, OUT, PPO, SEED, load_policy


def main():
    torch.set_num_threads(3)
    start = time.monotonic()
    data = rows()
    blocks = read(OUT / "plan.json")["ppo_blocks"]
    base, head = frozen()
    print("loaded", torch.xpu.get_device_name(), flush=True)
    for n in range(INITIAL + 1, LAST + 1):
        ids = blocks[n - 1]
        prompts = [data[i] for i in ids]
        for arm in PPO:
            if (OUT / f"{arm}-{n}.json").exists() or (
                CACHE / f"{arm}-{n}.request"
            ).exists():
                continue
            while n > INITIAL + 1 and not (OUT / f"{arm}-{n - 1}.json").exists():
                time.sleep(0.2)
            actor = load_policy(arm, n - 1, "xpu")
            t0 = time.monotonic()
            samples = draw_batch(base, head, actor, prompts, SEED + 500 * n, True)
            assert [s["id"] for s in samples] == ids
            assert all(1 <= len(s["actions"]) <= 32 for s in samples)
            target = CACHE / f"{arm}-{n}.draw"
            torch.save(samples, target)
            duration = time.monotonic() - t0
            dump(
                CACHE / f"{arm}-{n}.request",
                {"arm": arm, "n": n, "seconds": duration, "seed": SEED + 500 * n},
            )
            print(
                f"draw {n}/{LAST} {arm} in {duration:.1f}s elapsed={time.monotonic() - start:.1f}s peak={torch.xpu.max_memory_allocated() / 2**30:.2f} GiB"
            )
    while not all((OUT / f"{k}-{LAST}.json").exists() for k in PPO):
        time.sleep(0.2)
    dump(
        OUT / "rollouts.json",
        {
            "seconds": time.monotonic() - start,
            "device": torch.xpu.get_device_name(),
            "peak_gib": torch.xpu.max_memory_allocated() / 2**30,
        },
    )


if __name__ == "__main__":
    main()
