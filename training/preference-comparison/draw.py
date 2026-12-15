"""Generate on the same 128 helpful prompts with a common Gumbel stream."""

import time

from design import ARMS, OUT, SEED, dump, read, rows
from direct import adapter
from generate import draw_batch, frozen


def main():
    t0 = time.monotonic()
    d = rows()
    prompts = [d[i] for i in read(OUT / "design.json")["draw_ids"]]
    assert all(r["part"] == "test" for r in prompts)
    base, head = frozen()
    results = {}
    seed = SEED + 100000
    chunk = read(OUT / "ppo-train.json")["chunk"]
    for i, key in enumerate(ARMS, 1):
        pi = adapter(key, device="xpu")
        replies = draw_batch(base, head, pi, prompts, seed, False, chunk=chunk)
        results[key] = replies
        dump(OUT / "draws.json", {"seed": seed, "policies": results})
        print(
            f"sample {i}/4 elapsed={time.monotonic() - t0:.1f}s {key} stops={sum(r['stop'] == 'eos' for r in replies)}"
        )


if __name__ == "__main__":
    main()
