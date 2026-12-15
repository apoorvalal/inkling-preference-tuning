"""Offline sidebar. Reflect only completed optimizer work and atomic generation files."""

import json
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
LABELS = {
    "ppo4k": "PPO · 4k",
    "ppo104k": "PPO · 104k",
    "dpo4k": "DPO · 4k",
    "dpo104k": "DPO · 104k",
    "human": "DPO · human labels",
}


def load(f):
    return json.loads(f.read_text())


def log(f):
    p = ROOT / "logs" / (f + ".log")
    return p.read_text(errors="replace") if p.exists() else ""


def bar(title, done, total, note, amount=None):
    value = amount or f"{done:,} / {total:,}"
    return f'<section><div><b>{title}</b><strong>{value}</strong></div><progress value="{done}" max="{total}"></progress><small>{note}</small></section>'


def refresh():
    body = ""
    c = log("cuda")
    for arm, title in LABELS.items():
        p = arm.startswith("ppo")
        last = 32 if p else 4
        done = max(
            [i for i in range(1, last + 1) if (OUT / f"{arm}-{i}.json").exists()]
            + [8 if p else 0]
        )
        total = last if p else 512
        step = done if p else done * 128
        if not p and done < last:
            part = re.findall(rf"dpo {arm} epoch={done + 1} (\d+)/128", c)
            if part:
                step += int(part[-1])
        note = "Rounds · resumed at 8" if p else "Updates · four passes"
        frozen = done if not p else done // 4 * 4
        item = OUT / f"{arm}-{frozen}.json"
        if item.exists():
            row = load(item)
            note += f" · KL {row['calibration_kl']:.3f} at {frozen}"
        body += bar(title, step, total, note)
    count = len(list(OUT.glob("samples-*.json")))
    manifest = OUT / "frozen.json"
    end = len(load(manifest)["policies"]) if manifest.exists() else 7
    body += bar(
        "Side-by-side replies", count, end, "64 prefixes · two shared draws per prefix"
    )
    final = (ROOT / "reader.html").exists() and (OUT / "verified.json").exists()
    phase = (
        "Complete"
        if final
        else "Sampling frozen policies"
        if count or manifest.exists()
        else "Fitting policies"
    )
    if not final and any(
        "Traceback" in log(f)[-1600:] for f in ("cuda", "arc", "probes")
    ):
        phase = "Checking the run"
    extra = '<a href="reader.html">Compare replies ↗</a>' if final else ""
    meta = "" if final else '<meta http-equiv="refresh" content="7">'
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">{meta}<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling · Training progress</title><style>
:root{{color-scheme:light dark;--bg:#f9f8f4;--fg:#152635;--sub:#58646e;--green:#006354;--rule:#d5deda;--alt:#634796}}
@media(prefers-color-scheme:dark){{:root{{--bg:#161e23;--fg:#e9f2ee;--sub:#aebbc4;--green:#7adab4;--rule:#314149;--alt:#bba7fa}}}}
body{{font:14px/1.42 system-ui,sans-serif;margin:0;background:var(--bg);color:var(--fg)}}
main{{max-width:660px;margin:auto;padding:clamp(16px,5vw,30px)}}b{{font-weight:590}}strong,a{{color:var(--green);font-weight:600}}
a{{display:block;margin:1rem 0}}div{{display:flex;align-items:baseline;justify-content:space-between;gap:6px;flex-wrap:wrap}}
header{{font-size:.85rem;letter-spacing:.04em}}h1{{font:550 30px/1.15 Georgia,serif;letter-spacing:-.04em;margin:22px 0 8px}}
section{{margin:21px 0}}small,p{{color:var(--sub);margin:.35rem 0}}p{{font-size:13px}}progress{{display:block;width:100%;height:6px;border-radius:4px;overflow:hidden;appearance:none;border:0;margin:6px 0}}
progress::-webkit-progress-bar{{background:var(--rule)}}progress::-webkit-progress-value{{background:var(--green)}}section:nth-of-type(n+3):nth-of-type(-n+5) progress::-webkit-progress-value{{background:var(--alt)}}
footer{{border-top:1px solid var(--rule);margin-top:24px;padding-top:10px}}*{{font-variant-numeric:tabular-nums}}
</style><main><header><div><b>INKLING</b><strong>{phase}</strong></div></header><h1>PPO and DPO under pressure</h1>
<p>Both ModernBERT Large fits · 4,096 training prompts</p>{extra}{body}
<footer><p>KL is measured from the supervised policy in nats per token. The checkpoints retain their full updates.</p><div><small>B60 + RTX 5070</small><small>{datetime.now():%H:%M:%S} local</small></div></footer></main></html>"""
    tmp = ROOT / "progress.tmp"
    tmp.write_text(page)
    tmp.replace(ROOT / "progress.html")
    return final


if __name__ == "__main__":
    while not refresh():
        time.sleep(5)
