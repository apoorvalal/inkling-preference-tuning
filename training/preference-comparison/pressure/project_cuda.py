"""Apply a frozen output adapter on CUDA. Same Gumbel draws for each full batch."""

import hashlib
import sys

import torch
from design import read, sha
from direct import get_head, logits

from settings import OUT, load_policy, path


@torch.inference_mode()
def main():
    send = sys.stdout.buffer
    sys.stdout = sys.stderr
    receive = sys.stdin.buffer
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    manifest = read(OUT / "frozen.json")
    config = read(OUT / "prefixes.json")
    assert manifest["prefixes"] == sha(OUT / "prefixes.json")
    head = get_head()
    lengths = [len(r["x"]) for r in config["prefixes"]]
    steps = max(lengths) + config["limit"] - min(lengths)
    count = len(lengths) * config["draws"]
    send.write(b"ready\n")
    send.flush()
    for command in iter(receive.readline, b""):
        arm = command.decode().strip()
        spec = manifest["policies"][arm]
        if spec["sha256"]:
            assert spec["sha256"] == sha(path(arm, spec["step"]))
        actor = load_policy(arm, spec["step"], "cuda")
        generator = torch.Generator(device="cuda").manual_seed(config["seed"])
        fingerprint = hashlib.sha256()
        for _ in range(steps):
            piece = bytearray(receive.read(count * head.shape[1] * 2))
            assert len(piece) == count * head.shape[1] * 2
            x = torch.frombuffer(piece, dtype=torch.bfloat16).reshape(count, -1).cuda()
            z = logits(actor, head, x) / config["temperature"]
            exp = torch.empty_like(z).exponential_(generator=generator)
            fingerprint.update(exp[:, :2].contiguous().cpu().numpy().tobytes())
            selected = (z - exp.clamp_min_(1e-35).log_()).argmax(-1)
            logp = z.log_softmax(-1)
            entropy = -(logp.exp() * logp).sum(-1)
            # Token ids <2**24 are exactly representable by float32.
            stats = torch.stack(
                [
                    selected.float(),
                    entropy,
                    logp.max(-1).values.exp(),
                    logp.gather(1, selected[:, None])[:, 0],
                ],
                1,
            )
            send.write(stats.cpu().numpy().tobytes())
            send.flush()
        send.write(fingerprint.digest())
        send.flush()


if __name__ == "__main__":
    main()
