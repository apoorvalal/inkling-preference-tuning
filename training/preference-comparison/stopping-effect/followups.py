"""Use the realized tails after eight policy-generated actions as conditional continuations."""

from collections import defaultdict

import numpy as np

from analyze import RMS, write_csv


def downstream(p, panels):
    samples = {}
    rows = []
    for arm, obs in panels.items():
        groups = defaultdict(list)
        for r in obs:
            for d in r["paths"]:
                # An observed ninth, non-EOS token supplies a sample from
                # pi(. | prefix, continue). The risk set differs by policy.
                if len(d["actions"]) < 9 or d["actions"][8] == 199999:
                    continue
                assert d["scores"]["8"]["end"] == "limit"
                groups[(r["state"], tuple(d["actions"][:8]))].append(d)
        own = []
        for (i, tokens), paths in groups.items():
            z = p["states"][i]
            assert len({d["scores"]["8"]["idx"] for d in paths}) == 1
            probs = [d["p"][8] for d in paths]
            tau = {
                rm: np.mean(
                    [d["scores"]["8"][rm] - d["scores"]["16"][rm] for d in paths]
                )
                for rm in RMS
            }
            own.append({"state": i, "p": np.mean(probs), "tau": {"8": tau}})
            rows.append(
                {
                    "policy": arm,
                    "hh_id": z["id"],
                    "state": i,
                    "origin": z["origin"],
                    "prefix_id": len(own) - 1,
                    "added_tokens": " ".join(map(str, tokens)),
                    "eos_probability": np.mean(probs),
                    "observed_continuations": len(paths),
                    "effect_4k": tau["4k"],
                    "effect_104k": tau["104k"],
                }
            )
        samples[arm] = own
        print(
            "Follow-up",
            arm,
            len(own),
            "prefixes from",
            sum(map(len, groups.values())),
            "retained draws",
        )
    write_csv("followups.csv", rows)
    return samples
