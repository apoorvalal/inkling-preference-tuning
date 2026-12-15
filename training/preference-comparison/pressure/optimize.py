"""Single CUDA worker. Service B60 rollouts between DPO updates to share one FP32 vocabulary head."""

import time
from copy import deepcopy

import numpy as np
import policy
import torch
from calibrate import distance
from design import CACHE as OLD_CACHE
from design import NCAL, NTRAIN, ORIG, dump, read, rows, sha
from design import OUT as OLD
from direct import States, get_head, logprob, margin, score_pairs
from modern_data import tokenizer
from ppo_worker import judges, rewards
from torch import nn
from torch.nn import functional as F

from settings import (
    ACTOR_LR,
    BETA,
    CACHE,
    DPO,
    DPO_LR,
    EPOCHS,
    INITIAL,
    KEYS,
    LAST,
    OUT,
    PPO,
    SEED,
    STEPS,
    freeze,
    load_policy,
    path,
    resume_path,
)


def checkpoint(file, obj):
    tmp = file.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(file)


class Worker:
    def __init__(self):
        torch.manual_seed(SEED)
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("highest")
        policy.BETA = BETA
        policy.EPOCHS = STEPS
        policy.CHUNK = 96
        self.start = time.monotonic()
        self.plan = read(OUT / "plan.json")
        self.data = rows()
        self.ref = load_policy("sft", 0, "cuda")
        self.head = get_head()
        self.tok = tokenizer()
        self.nets = judges()
        self.queue = [
            (arm, n)
            for n in range(INITIAL + 1, LAST + 1)
            for arm in PPO
            if not (OUT / f"{arm}-{n}.json").exists()
        ]
        self.states = States()
        self.base = torch.load(
            OLD_CACHE / "reference.pt", weights_only=True, map_location="cuda"
        )
        self.cal = self.states.take(list(range(NTRAIN, NTRAIN + NCAL)))[0]
        self.hold = list(range(NTRAIN + NCAL, len(self.data)))
        self.train = list(range(NTRAIN))
        print(
            "Loaded", torch.cuda.get_device_name(), len(self.queue), "PPO updates left"
        )

    def diagnostics(self, model):
        kl = distance(model, self.ref, self.head, self.cal)
        tilt = margin(
            score_pairs(model, self.head, self.states, self.hold)
            - self.base[self.hold].cpu()
        )
        return {
            "calibration_kl": kl,
            "hh_direction": float((0.5 + 0.5 * tilt.sign()).mean()),
            "hh_mean_shift": tilt.mean().item(),
            "hh_loss": F.softplus(-BETA * tilt).mean().item(),
        }

    def service(self):
        if not self.queue:
            return
        arm, n = self.queue[0]
        req = CACHE / f"{arm}-{n}.request"
        if not req.exists():
            return
        start = time.monotonic()
        data = read(req)
        assert data["arm"] == arm and data["n"] == n
        file = CACHE / f"{arm}-{n}.draw"
        samples = torch.load(file, map_location="cpu", weights_only=True)
        assert [r["id"] for r in samples] == self.plan["ppo_blocks"][n - 1]
        actor = load_policy(arm, n - 1, "cuda").requires_grad_(True).train()
        critic = nn.Linear(self.head.shape[1], 1, device="cuda")
        opt = torch.optim.AdamW(
            [
                {"params": actor.parameters(), "lr": ACTOR_LR},
                {"params": critic.parameters(), "lr": 2e-4},
            ],
            weight_decay=0,
            foreach=False,
        )
        last = torch.load(
            resume_path(arm, n - 1), weights_only=True, map_location="cpu"
        )
        for k, v in actor.state_dict().items():
            assert torch.equal(v.cpu(), last["actor"][k])
        critic.load_state_dict(last["critic"])
        opt.load_state_dict(last["opt"])
        opt.param_groups[0]["lr"] = ACTOR_LR
        center = last["center"]
        net = self.nets[KEYS[PPO.index(arm)]]
        scores = rewards(net, self.tok, [s["prompt"] + s["reply"] for s in samples])
        for s, score in zip(samples, scores, strict=True):
            s["reward"] = score
            for k in ("h", "y", "old"):
                s[k] = s[k].cuda()
        result = policy.update(
            actor, critic, self.ref, self.head, opt, samples, center, 1.0
        )
        assert len(result["steps"]) == STEPS and torch.isfinite(actor.up.weight).all()
        checkpoint(
            resume_path(arm, n),
            {
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "opt": opt.state_dict(),
                "center": center,
            },
        )
        freeze(actor, arm, n)
        if n % 4 == 0:
            result.update(self.diagnostics(actor))
        result.update(
            data,
            beta=BETA,
            lr=ACTOR_LR,
            center=center,
            update_seconds=time.monotonic() - start,
            sha256=sha(path(arm, n)),
            samples=[
                {k: v for k, v in s.items() if not torch.is_tensor(v)} for s in samples
            ],
        )
        dump(OUT / f"{arm}-{n}.json", result)
        self.queue.pop(0)
        req.unlink()
        file.unlink()
        print(
            f"ppo {n}/{LAST} {arm} raw_reward={result['mean_reward']:.3f} rollout_kl={result['kl_after']:.4f} time={result['update_seconds']:.1f}s peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB"
        )

    def labels(self):
        target = OUT / "labels.json"
        if target.exists():
            return read(target)
        texts = [
            r["prompt"] + r[k] for r in self.data[:NTRAIN] for k in ("win", "lose")
        ]
        info = {"sample": self.plan["sample_sha256"], "scores": {}, "sources": {}}
        for arm, key, source in zip(
            DPO[:2],
            KEYS,
            [
                OLD / "reward-matched.safetensors",
                ORIG / "modernbert" / "large.safetensors",
            ],
            strict=True,
        ):
            info["sources"][arm] = sha(source)
            values = []
            for start in range(0, len(texts), 512):
                self.service()
                values.extend(
                    rewards(self.nets[key], self.tok, texts[start : start + 512])
                )
                print(f"score {arm} {len(values)}/{len(texts)}")
            v = np.array(values).reshape(-1, 2)
            assert np.isfinite(v).all()
            info["scores"][arm] = v.tolist()
            print(
                arm,
                "agrees with human",
                sum(v[:, 0] > v[:, 1]),
                "ties",
                sum(v[:, 0] == v[:, 1]),
            )
        dump(target, info)
        return info

    def direct(self):
        labels = self.labels()
        assert labels["sample"] == self.plan["sample_sha256"]
        gen = torch.Generator().manual_seed(SEED + 33)
        orders = [
            torch.randperm(NTRAIN, generator=gen).split(32) for _ in range(EPOCHS)
        ]
        for arm in DPO:
            if arm == "human":
                label = torch.ones(NTRAIN, device="cuda")
            else:
                label = margin(
                    torch.tensor(labels["scores"][arm], device="cuda")
                ).sign()
            pi = deepcopy(self.ref).requires_grad_(True).train()
            opt = torch.optim.AdamW(pi.parameters(), lr=DPO_LR, weight_decay=0)
            for epoch, order in enumerate(orders, 1):
                info = OUT / f"{arm}-{epoch}.json"
                state = CACHE / f"{arm}-{epoch}.pt"
                if info.exists():
                    last = torch.load(state, map_location="cpu", weights_only=True)
                    pi.load_state_dict(last["actor"])
                    opt.load_state_dict(last["opt"])
                    continue
                losses = []
                elapsed = 0.0
                for j, batch in enumerate(order, 1):
                    self.service()
                    start = time.monotonic()
                    ix = batch.tolist()
                    opt.zero_grad(set_to_none=True)
                    delta = margin(
                        logprob(pi, self.head, *self.states.take(ix)) - self.base[ix]
                    )
                    if j == 1 and epoch == 1:
                        assert delta.abs().max().item() < 0.001
                    # RM ties get a symmetric half-weight on each ordering.
                    p = 0.5 + 0.5 * label[ix]
                    loss = F.binary_cross_entropy_with_logits(BETA * delta, p)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        pi.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    losses.append(loss.item())
                    elapsed += time.monotonic() - start
                    if j % 16 == 0:
                        print(
                            f"dpo {arm} epoch={epoch} {j}/{len(order)} loss={np.mean(losses[-16:]):.4f}"
                        )
                self.service()
                checkpoint(state, {"actor": pi.state_dict(), "opt": opt.state_dict()})
                freeze(pi, arm, epoch)
                report = self.diagnostics(pi)
                self.service()
                end = []
                for i in range(0, NTRAIN, 256):
                    self.service()
                    ix = self.train[i : i + 256]
                    end.append(
                        margin(
                            score_pairs(pi, self.head, self.states, ix)
                            - self.base[ix].cpu()
                        )
                    )
                d = torch.cat(end)
                result = dict(
                    **report,
                    epoch=epoch,
                    arm=arm,
                    seconds=elapsed,
                    beta=BETA,
                    lr=DPO_LR,
                    losses=losses,
                    train_loss=F.binary_cross_entropy_with_logits(
                        BETA * d, 0.5 + 0.5 * label.cpu()
                    ).item(),
                    train_direction=float(
                        (0.5 + 0.5 * (label.cpu() * d).sign()).mean()
                    ),
                    sha256=sha(path(arm, epoch)),
                )
                dump(info, result)
                print(
                    f"frozen {arm} epoch={epoch} KL={report['calibration_kl']:.5f} train_loss={result['train_loss']:.4f}"
                )

    def run(self):
        self.direct()
        while self.queue:
            self.service()
            time.sleep(0.12)
        dump(
            OUT / "optimized.json",
            {
                "seconds": time.monotonic() - self.start,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "device": torch.cuda.get_device_name(),
            },
        )
        print("Finished all scheduled fits.")


if __name__ == "__main__":
    Worker().run()
