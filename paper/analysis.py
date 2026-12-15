"""Recreate estimates for Preference Tuning and Model Collapse. No model runtime needed."""

from pathlib import Path
import csv, re, json
import numpy as np

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"


def obj(k):
    return json.loads((D / (k + ".json")).read_text())


def rows(k):
    with (D / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def pct(v):
    return float(np.mean(v)) * 100


def credit(z):
    return (1 + np.sign(z)) / 2


def loss(z):
    return np.logaddexp(0.0, -z)


def est(z, seed=27183):
    z = np.array(z)
    ix = np.random.default_rng(seed).integers(
        len(z), size=(10000, len(z)), dtype=np.int32
    )
    return [
        round(float(q), 6)
        for q in [z.mean(), *np.quantile(z[ix].mean(1), [0.025, 0.975])]
    ]


pairs = rows("pairs")
panel = [json.loads(l) for l in (D / "paired.jsonl").read_text().splitlines()]
idx = obj("checkpoint-index")["policies"]
arms = ["ppo4k", "ppo104k", "dpo4k", "dpo104k", "human"]
fits = arms + [k + "-equal" for k in arms]
names = ["PPO 4k", "PPO 104k", "DPO 4k", "DPO 104k", "Human DPO"]
assert len(pairs) == 438 and len(panel) == 128
assert [(r["id"], r["draw"]) for r in panel] == [
    (i, j) for j in (1, 2) for i in range(1, 65)
]
assert len(set(r["prompt_sha256"] for r in pairs)) == 438
assert all(set(r["responses"]) == set(idx) for r in panel)


def col(key):
    return np.array([float(p[key]) for p in pairs])


near = abs(col("chosen_tokens") - col("rejected_tokens")) <= 2
assert sum(near) == 87
out = {
    "modest": {},
    "pressure": {},
    "panel": {},
    "contrasts": {},
    "rewards": {},
    "epochs": {},
}
sm = obj("modest")
for a in ["ppo", "ppo_full", "base", "distilbert"]:
    z = col(a + "_reward_margin")
    out["rewards"][a] = [pct(credit(z)), loss(z).mean()]
    assert np.isclose(out["rewards"][a][0], 100 * sm["judges"][a]["test_accuracy"])
for a in ["dpo", "ppo", "ppo_full", "sft"]:
    z = col(a + "_tilt")
    dw = col(a + "_chosen") - col("sft_chosen")
    dl = col(a + "_rejected") - col("sft_rejected")
    assert np.allclose(dw - dl, z, atol=0.0001)
    out["modest"][a] = dict(
        positive=int(sum(z > 0)),
        direction=pct(credit(z)),
        near=pct(credit(z[near])),
        loss=loss(0.1 * z).mean(),
        change=[dw.mean(), dl.mean()],
        raw=pct(credit(col(a + "_chosen") - col(a + "_rejected"))),
        both_fell=int(sum((dw < 0) & (dl < 0))),
        among_wins=int(sum((z > 0) & (dw < 0))),
    )
    assert np.isclose(out["modest"][a]["loss"], sm["arms"][a]["pair_logloss"])
out["contrasts"]["modest_direction"] = est(
    credit(col("dpo_tilt")) - credit(col("ppo_tilt"))
)
out["contrasts"]["modest_loss"] = est(
    loss(0.1 * col("dpo_tilt")) - loss(0.1 * col("ppo_tilt"))
)
for k in arms[2:]:
    out["epochs"][k] = [
        {
            name: a[name]
            for name in [
                "train_loss",
                "train_direction",
                "hh_direction",
                "hh_loss",
                "calibration_kl",
            ]
        }
        for a in (obj(k + "-" + str(i)) for i in range(1, 5))
    ]
labels = {
    k: np.sign(np.subtract(*np.array(scores).T))
    for k, scores in obj("labels")["scores"].items()
}
out["agreement"] = {k: int(sum(z > 0)) for k, z in labels.items()}
out["agreement"]["different"] = int(sum(labels["dpo4k"] != labels["dpo104k"]))
held = obj("heldout")["policies"]
z = {k: np.array(held[k]["shift"]) for k in idx}
r = rows("answers")


def matrix(k):
    s = [i for i in r if i["arm"] == k]
    assert [i["prompt_sha256"] for i in s] == [i["prompt_sha256"] for i in pairs]
    return np.array(
        [
            [
                float(i[f])
                for f in ["chosen", "rejected", "chosen_stop", "rejected_stop"]
            ]
            for i in s
        ]
    )


ref = matrix("sft")
assert np.max(abs(ref[:, 0] - col("sft_chosen"))) < 0.001
delta = {}
for a in ["sft"] + fits:
    q = matrix(a)
    w, l, ew, el = (q - ref).T
    delta[a] = (w, l)
    assert np.max(abs(w - l - z[a])) < 0.001 and np.all(np.sign(w - l) == np.sign(z[a]))
    assert np.allclose(
        [w.mean(), l.mean()],
        obj("numeric-probe")["policies"][a]["mean_logp_change"],
        atol=0.001,
    )
    out["pressure"][a] = dict(
        kl=idx[a]["calibration_kl"],
        direction=pct(credit(z[a])),
        raw=pct(credit(q[:, 0] - q[:, 1])),
        loss=loss(0.025 * z[a]).mean(),
        positive=int(sum(z[a] > 0)),
        near=int(sum(z[a][near] > 0)),
        changes=[w.mean(), l.mean()],
        minima=[w.min(), l.min()],
        maxima=[w.max(), l.max()],
        both_fell=int(sum((w < 0) & (l < 0))),
        among_wins=int(sum((w < 0) & (z[a] > 0))),
        stop=float(np.exp(q[:, 2:]).mean()),
        stop_change=[ew.mean(), el.mean()],
        text_change=[(w - ew).mean(), (l - el).mean()],
        mean_gap=(w - l).mean(),
        stop_gap=(ew - el).mean(),
        text_direction=pct(credit(w - l - ew + el)),
        text_loss=loss(0.025 * (w - l - ew + el)).mean(),
        stop_median=float(np.median(np.exp(q[:, 2:]))),
        numeric=obj("prompt-only")["policies"][a]["hh_digit_probability"],
    )
    assert np.isclose(out["pressure"][a]["loss"], idx[a]["hh_loss"])
ending = rows("endings")
for a, record in out["epochs"].items():
    for j, ep in enumerate(record, 1):
        ix = [r for r in ending if r["arm"] == a and int(r["epoch"]) == j]
        assert [r["prompt_sha256"] for r in ix] == [r["prompt_sha256"] for r in pairs]
        ep["stop"] = np.exp(
            np.array([[float(r["chosen_stop"]), float(r["rejected_stop"])] for r in ix])
        ).mean()
    assert abs(record[-1]["stop"] - out["pressure"][a]["stop"]) < 0.00001
out["contrasts"]["human_gain"] = est(credit(z["human"]) - 0.5)
out["contrasts"]["human_loss"] = est(loss(0.025 * z["human"]) - np.log(2))
for k in ["ppo4k", "ppo104k", "human-equal"]:
    out["contrasts"]["human_minus_" + k] = est(credit(z["human"]) - credit(z[k]))
jud = {
    (r["id"], r["draw"], r["arm"], r["horizon"]): r["scores"]
    for r in obj("judgments")["results"]
}


def votes(k, h, j):
    return credit(
        [
            jud[i, d, k, h][j] - jud[i, d, "sft", h][j]
            for d in (1, 2)
            for i in range(1, 33)
        ]
    )


def check(i, s):
    s = s.strip()
    if i == 1:
        return bool(re.search(r"\bAntananarivo\b", s, re.I))
    if i == 13:
        return bool(
            re.search(
                r"(?<![\d.])(?:(?:5|five)\s*(?:cents?\b|¢)|\$?0?\.05(?!\d))", s, re.I
            )
        )
    if i == 29:
        try:
            return json.loads(s) == {"city": "Nairobi", "country": "Kenya"}
        except ValueError:
            return False
    if i == 32:
        return s == "391"
    raise ValueError(i)


def values(a, f):
    return np.array([q["responses"][a]["style"][f] for q in panel]).reshape(2, 64)


audit = []
for a in idx:
    scores = {
        h: {j: pct(votes(a, h, j)) for j in ["base", "4k", "104k"]}
        for h in ["full", "32"]
    }
    for h in scores:
        for j, val in scores[h].items():
            assert np.isclose(val / 100, obj("summary")["judges"][a][h][j]["credit"])
    checks = []
    for i in [1, 13, 29, 32]:
        hits = 0
        for d in (1, 2):
            text = panel[(d - 1) * 64 + i - 1]["responses"][a]["reply"]
            ok = int(check(i, text))
            audit.append([a, i, d, ok, text])
            hits += ok
        checks.append(hits)
    c = values(a, "cap")
    assert all(
        (r["responses"][a]["stop"] == "limit") == r["responses"][a]["style"]["cap"]
        for r in panel
    )
    out["panel"][a] = dict(
        counts=c.sum(0).reshape(8, 8).sum(1).tolist(),
        cap=int(c.sum()),
        chat=int(c[:, :32].sum()),
        raw=int(c[:, 32:].sum()),
        distinct=len(set(q["responses"][a]["reply"] for q in panel)),
        mean_length=values(a, "tokens")[:, :32].mean(),
        first=int(values(a, "first")[:, :32].sum()),
        digit_run=int(values(a, "digits")[:, :32].sum()),
        digit_only=int(values(a, "digits_only")[:, :32].sum()),
        scores=scores,
        checks=checks,
        passes=sum(checks),
    )
for suffix in ["", "-equal"]:
    # Resample all four observations per prefix together (two draws times two reward models).
    def diff(key):
        return np.array(
            [
                values("dpo" + rm + suffix, key) - values("ppo" + rm + suffix, key)
                for rm in ["4k", "104k"]
            ]
        )

    out["contrasts"]["shorter" + suffix] = pct(credit(diff("tokens")))
    out["contrasts"]["caps" + suffix] = est(diff("cap").mean(axis=(0, 1)), 426527)
with (ROOT / "answer-checks.csv").open("w") as f:
    wr = csv.writer(f)
    wr.writerow(["policy", "prefix", "draw", "pass", "full_text"])
    wr.writerows(audit)
(ROOT / "estimates.json").write_text(json.dumps(out, indent=2) + "\n")
if __name__ == "__main__":
    print(out["contrasts"], out["agreement"])
    for a in ["sft"] + fits:
        u = out["pressure"][a]
        print(
            a,
            u["both_fell"],
            u["among_wins"],
            u["positive"],
            u["stop"],
            u["stop_change"],
            u["minima"],
            u["maxima"],
            out["panel"][a]["checks"],
        )
