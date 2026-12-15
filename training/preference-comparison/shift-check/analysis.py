"""Recalculate the exploratory statistics from local scores. Requires NumPy only."""

from pathlib import Path
import csv, hashlib, json
import numpy as np

here = Path(__file__).resolve().parent
run = here.parent / "pressure" / "results"
read = lambda f: json.loads(f.read_text())
sample = here.parent / "results" / "sample.jsonl"
assert (
    hashlib.sha256(sample.read_bytes()).hexdigest()
    == read(run / "labels.json")["sample"]
)
data = [json.loads(line) for line in sample.read_text().splitlines()]
assert all(i == x["id"] for i, x in enumerate(data))
fit, test = ([x for x in data if x["part"] == part] for part in ("fit", "test"))
assert (len(fit), len(test)) == (4096, 438)
index = {x["id"]: i for i, x in enumerate(test)}


def gap(pop):
    return np.array([len(q["w"]) - len(q["l"]) for q in pop])


def length_info(pop):
    t = gap(pop)
    return dict(
        n=len(t),
        longer=int(sum(t > 0)),
        shorter=int(sum(t < 0)),
        equal=int(sum(t == 0)),
        mean_difference=float(t.mean()),
        longer_given_unequal=float((t[t != 0] > 0).mean()),
    )


def loss(z):
    return float(np.logaddexp(0, -z).mean())


train = gap(fit)
g = gap(test)
b = 0.0
for i in range(12):
    q = 1 / (1 + np.exp(b * train))
    b += np.dot(train, q) / np.sum(train**2 * q * (1 - q))
pairs = list(csv.DictReader((here.parent / "results" / "pairs.csv").open()))
rows = list(csv.DictReader((run / "answers.csv").open()))


def scores(k):
    arm = [r for r in rows if r["arm"] == k]
    assert [a["prompt_sha256"] for a in arm] == [r["key"] for r in test]
    return np.array(
        [
            [
                float(r[z])
                for z in ("chosen", "rejected", "chosen_stop", "rejected_stop")
            ]
            for r in arm
        ]
    )


w, l, we, le = (scores("human") - scores("sft")).T
d = w - l
end = we - le
out = {
    "length": {
        k: length_info(pop)
        for k, pop in [("train", fit), ("test", test)]
        + [
            (u, [x for x in fit if x["group"].startswith(u)])
            for u in ("helpful", "harmless")
        ]
    }
}
out["length"].update(
    length_only_coefficient=float(b),
    length_only_test_loss=loss(b * g),
    null_loss=float(np.log(2)),
    human_dpo_test_loss=loss(0.025 * d),
    tilt_longer=int(sum(d * g > 0)),
    stop_fell=int(sum(we < 0) + sum(le < 0)),
)
for k, mask in [("longer_chosen", g > 0), ("shorter_chosen", g < 0), ("equal", g == 0)]:
    out["length"][k] = dict(
        n=int(mask.sum()),
        positive=int(sum(d[mask] > 0)),
        mean=float(d[mask].mean()),
        mean_text=float((d - end)[mask].mean()),
        mean_stop=float(end[mask].mean()),
    )

tail = read(here / "first_token.json")
assert tail["ids"] == list(index)
out["tail"] = {}
for t, models in tail["values"].items():
    out["tail"][t] = {k: np.mean(v, axis=0).tolist() for k, v in models.items()}
    assert max(np.array(models["sft"])[:, 0]) < 0.01001
control = read(here / "control_scores.json")
cases = read(here / "controls.json")
assert control["ids"] == [p["id"] for p in cases]
for c in cases:
    row = data[c["id"]]
    w0, w1 = row["win"].split(), c["other"].split()
    assert sorted(w0) == sorted(w1) and w0 != w1 and (w0[0], w0[-1]) == (w1[0], w1[-1])
    assert c["w"] == row["w"] and sorted(c["w"]) == sorted(c["l"])
out["intact"] = {"n": len(cases)}
for arm in (
    "sft",
    "human",
    "dpo4k",
    "dpo104k",
    "ppo4k",
    "ppo104k",
    "rm-4k",
    "rm-104k",
    "rm-base",
):
    v = np.array(control[arm])
    saved = {"raw": int(sum(v[:, 0] > v[:, 1]))}
    if not arm.startswith("rm-") and arm != "sft":
        z = v - np.array(control["sft"])
        saved.update(
            relative=int(sum(z[:, 0] > z[:, 1])),
            mean_differences=z.mean(0).tolist(),
            both_decline=int(np.all(z < 0, axis=1).sum()),
        )
    out["intact"][arm] = saved
fresh = read(here / "fresh_scores.json")
assert len(set(fresh["ids"])) == 128 and set(fresh["ids"]) <= set(index)
vals = {name: np.array(values) for name, values in fresh["scores"].items()}
out["on_hh"] = {"n": len(fresh["ids"])}
for k, col in [("base", "base"), ("4k", "ppo"), ("104k", "ppo_full")]:
    original = np.array(
        [float(pairs[index[i]][col + "_reward_margin"]) for i in fresh["ids"]]
    )
    assert np.max(np.abs(original - (vals[k][:, 0] - vals[k][:, 1]))) < 1.0e-5
for a, name in enumerate(fresh["columns"]):
    if a < 2:
        continue
    panel = read(here / (name + ".json"))
    assert fresh["ids"] == [x["id"] for x in panel]
    out["on_hh"][name] = dict(
        limit=sum(x["stop"] == "limit" for x in panel),
        digits=sum(x["reply"].strip().isdigit() for x in panel),
    )
for a, b0 in [(0, 1), (3, 0), (4, 0), (5, 0), (3, 2), (4, 2), (5, 2), (3, 4)]:
    votes = {name: np.sign(v[:, a] - v[:, b0]) for name, v in vals.items()}
    assert all((u != 0).all() for u in votes.values())
    key = fresh["columns"][a] + "_over_" + fresh["columns"][b0]
    out["on_hh"][key] = {name: int(sum(u > 0)) for name, u in votes.items()}
    out["on_hh"][key]["base_4k_agree"] = int(sum(votes["base"] == votes["4k"]))
(here / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(out["length"], out["intact"]["human"], out["on_hh"])
