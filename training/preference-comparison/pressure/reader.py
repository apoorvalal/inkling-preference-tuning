"""Make the stand-alone paired reader with no network or server dependencies."""

import json
import sys

from measure import ROOT, build


def render(target, spec, cfg, samples, summary, preview):
    keys = [k for k in samples if k in spec["policies"]]
    body = {
        "policies": {k: spec["policies"][k] for k in keys},
        "target": spec["target"],
        "key": spec["prefixes"][:12],
        "preview": preview,
        "prefixes": [
            {k: v for k, v in p.items() if k not in ("x", "hh_exact")}
            for p in cfg["prefixes"]
        ],
        "samples": {
            k: [
                {
                    "reply": s["reply"],
                    "stop": s["stop"],
                    "tokens": s["style"]["tokens"],
                    "repeat": s["style"]["repeat"],
                    "digits": s["style"].get("digits", 0),
                }
                for s in samples[k]
            ]
            for k in keys
        },
        "styles": summary["policies"],
    }
    safe = json.dumps(body, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    safe = safe.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (ROOT / "reader-template.html").read_text()
    assert template.count("/*PAYLOAD*/") == 1
    tmp = target.with_suffix(".tmp")
    tmp.write_text(template.replace("/*PAYLOAD*/", safe))
    tmp.replace(target)
    print(
        "Built", target.name, "with", sum(len(s) for s in samples.values()), "replies."
    )


if __name__ == "__main__":
    preview = "--preview" in sys.argv
    render(ROOT / "reader.html", *build(complete=not preview), preview)
