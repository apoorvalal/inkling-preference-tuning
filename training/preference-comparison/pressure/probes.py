"""Generate two common-noise draws at each literal prefix from every frozen policy."""

import os
import subprocess
import sys
import time

import numpy as np
import torch
from design import dump, read, sha
from features import EOS, TOKENIZER
from grouped import batch_experts
from packed import DEVICE, load_base

from settings import OUT, ROOT


def truncate(actions, mode):
    """Keep the sampled tokens exactly. Mark every truncation in the display."""
    seq = []
    for i, action in enumerate(actions):
        if action == EOS:
            return i + 1, TOKENIZER.decode(seq, skip_special_tokens=False), "eos"
        seq.append(action)
        if mode == "chat":
            text = TOKENIZER.decode(seq, skip_special_tokens=False)
            if "\n\nHuman:" in text or "\n\nAssistant:" in text:
                return (
                    i + 1,
                    text.split("\n\nHuman:")[0].split("\n\nAssistant:")[0],
                    "turn",
                )
    return len(actions), TOKENIZER.decode(seq, skip_special_tokens=False), "limit"


def cuda_server():
    env = os.environ.copy()
    for var in (
        "ZE_ENABLE_ALT_DRIVERS",
        "LD_LIBRARY_PATH",
        "TRITON_DEFAULT_BACKEND",
        "VIRTUAL_ENV",
    ):
        env.pop(var, None)
    exe = env.get("CUDA_PYTHON", "python3")
    return subprocess.Popen(
        [exe, "-u", str(ROOT / "project_cuda.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )


@torch.inference_mode()
def draw(model, server, arm, config):
    prompts = config["prefixes"] * config["draws"]
    n = len(prompts)
    assert n == 128
    lengths = np.array([len(p["x"]) for p in prompts])
    start, end = int(min(lengths)), int(max(lengths)) + config["limit"]
    forced = np.full((n, end), EOS, dtype=np.int64)
    for i, p in enumerate(prompts):
        forced[i, : len(p["x"])] = p["x"]
    server.stdin.write((arm + "\n").encode())
    server.stdin.flush()
    x = torch.tensor(forced[:, :start], device=DEVICE).contiguous()
    columns = []
    cache = None
    t0 = time.monotonic()
    for pos in range(start, end):
        result = model.model(input_ids=x, cache=cache, use_cache=True)
        cache = result.cache
        h = result.last_hidden_state[:, -1].contiguous()
        assert h.dtype == torch.bfloat16
        server.stdin.write(h.view(torch.uint16).cpu().numpy().tobytes())
        server.stdin.flush()
        chunk = server.stdout.read(n * 4 * 4)
        if len(chunk) != n * 4 * 4:
            raise RuntimeError("CUDA projection interrupted")
        stats = np.frombuffer(chunk, dtype=np.float32).reshape(n, 4)
        assert np.isfinite(stats).all()
        columns.append(stats)
        token = np.where(pos < lengths, forced[:, pos], stats[:, 0].astype(np.int64))
        x = torch.tensor(token, device=DEVICE)[:, None]
        if (pos - start + 1) % 30 == 0:
            print(
                f"decoding {arm} {pos - start + 1}/{end - start} elapsed={time.monotonic() - t0:.1f}s peak={torch.xpu.max_memory_allocated() / 2**30:.2f}GiB"
            )
    fingerprint = server.stdout.read(32)
    assert len(fingerprint) == 32
    del cache, result
    values = np.stack(columns, axis=1)
    replies = []
    for i, p in enumerate(prompts):
        col = len(p["x"]) - start
        seq = values[i, col : col + config["limit"]]
        actions = seq[:, 0].astype(int).tolist()
        used, reply, stop = truncate(actions, p["mode"])
        replies.append(
            {
                "id": p["id"],
                "draw": 1 + i // len(config["prefixes"]),
                "reply": reply,
                "stop": stop,
                "actions": actions[:used],
                "entropy": seq[:used, 1].tolist(),
                "top1": seq[:used, 2].tolist(),
                "logp": seq[:used, 3].tolist(),
            }
        )
    return {
        "arm": arm,
        "noise": fingerprint.hex(),
        "seconds": time.monotonic() - t0,
        "replies": replies,
    }


def main():
    torch.set_num_threads(3)
    t0 = time.monotonic()
    config = read(OUT / "prefixes.json")
    manifest = OUT / "frozen.json"
    if "--preload" not in sys.argv:
        assert manifest.exists()
    print("Loading the frozen B60 backbone", flush=True)
    model = batch_experts(load_base())
    while not manifest.exists():
        time.sleep(0.5)
    spec = read(manifest)
    assert sha(OUT / "prefixes.json") == spec["prefixes"]
    digest = sha(manifest)
    server = cuda_server()
    assert server.stdout.readline() == b"ready\n"
    print("Ready", torch.xpu.get_device_name())
    noise = None
    try:
        for i, (arm, v) in enumerate(spec["policies"].items(), 1):
            file = OUT / f"samples-{arm}.json"
            if file.exists():
                obj = read(file)
                assert obj["manifest"] == digest and obj["checkpoint"] == v["sha256"]
            else:
                start = time.monotonic()
                obj = draw(model, server, arm, config)
                obj.update(manifest=digest, checkpoint=v["sha256"])
                assert sha(manifest) == digest
                dump(file, obj)
                file.chmod(0o444)
                print(
                    f"completed {i}/{len(spec['policies'])} {arm} in {time.monotonic() - start:.1f}s"
                )
            if noise is None:
                noise = obj["noise"]
            assert obj["noise"] == noise
    finally:
        server.stdin.close()
        assert server.wait() == 0
    dump(
        OUT / "generated.json",
        {
            "seconds": time.monotonic() - t0,
            "noise": noise,
            "peak_gib": torch.xpu.max_memory_allocated() / 2**30,
            "policies": len(spec["policies"]),
        },
    )


if __name__ == "__main__":
    main()
