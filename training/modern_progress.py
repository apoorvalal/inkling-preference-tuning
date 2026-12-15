"""Render the local progress panel from the two training logs until evaluation finishes."""

import html
import json
import re
import time
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results/modernbert"
PATH = OUT / "progress.html"
CSS = """
:root{color-scheme:light dark;--bg:#f6f8f8;--ink:#132826;--soft:#536766;--border:#d8e2de;--sheet:white;--base:#117365;--large:#5059bc;--track:#e5edeb}
@media(prefers-color-scheme:dark){:root{--bg:#131918;--ink:#edf4f2;--soft:#abc0b9;--border:#34423f;--sheet:#1c2624;--base:#63d2b8;--large:#acb5ff;--track:#31413e}}
*{box-sizing:border-box}body{font:14px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--ink);margin:0;font-variant-numeric:tabular-nums}
main{max-width:760px;margin:auto;padding:clamp(14px,4vw,30px)}
header,div.line{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap}
h1{font-size:clamp(22px,5vw,32px);letter-spacing:-.035em;margin:.7rem 0 .2rem} h2{font-size:16px;margin:0;letter-spacing:-.02em}
p{margin:.15rem 0;color:var(--soft)}.label{letter-spacing:.12em;font-weight:700;text-transform:uppercase;font-size:11px;color:var(--base)}
section{background:var(--sheet);border:1px solid var(--border);border-radius:13px;padding:16px;margin:13px 0}
small,footer{color:var(--soft);font-size:12px}.pct{font-size:21px;font-weight:680;color:var(--accent)}
.bar{height:9px;border-radius:6px;background:var(--track);margin:14px 0 8px;overflow:hidden}.bar div{height:100%;background:var(--accent);border-radius:5px}
svg{display:block;width:100%;max-height:260px;margin:10px 0 0}
table{font-size:13px;width:100%;border-collapse:collapse;text-align:right}th:first-child,td:first-child{text-align:left}td,th{padding:7px 2px;border-bottom:1px solid var(--border)}
"""


def read(size):
    path = OUT / f"{size}.log"
    raw = path.read_text() if path.is_file() else ""
    pattern = r"(\d+)/(\d+) loss=([\d.]+) lr=[^ ]+ grad=[^ ]+ elapsed=([\d.]+)s"
    rows = [
        (int(i), int(n), float(loss), float(t))
        for i, n, loss, t in re.findall(pattern, raw)
    ]
    if not rows:
        return (
            f"<section><h2>ModernBERT {size.title()}</h2><p>Waiting for the first training step</p></section>",
            [],
            False,
        )
    i, n, loss, sec = rows[-1]
    done = (OUT / f"{size}-train.json").exists() and i == n
    age = time.time() - path.stat().st_mtime
    eta = max(1, round(((n - i) * sec / i - age) / 60))
    state = (
        "Saved"
        if done
        else "Saving"
        if i == n
        else "Check log"
        if age > 110 or "Traceback" in raw[-1600:]
        else f"~{eta} min left"
    )
    label, dev = (
        ("Base", "Intel Arc Pro B60")
        if size == "base"
        else ("Large", "NVIDIA RTX 5070")
    )
    block = f"""<section style="--accent:var(--{size})"><div class="line"><h2>ModernBERT {label}</h2><span class=pct>{i / n:.1%}</span></div>
    <p>{dev}</p><div class=bar><div style="width:{100 * i / n}%"></div></div>
    <div class=line><b>{i:,} / {n:,} steps</b><span>{state}</span></div>
    <div class=line><small>Training loss {loss:.4f}</small><small>{sec // 60:.0f}m {sec % 60:02.0f}s elapsed</small></div></section>"""
    return block, rows, done


def curve(series):
    out = [
        '<svg viewBox="0 0 380 156" role="img" aria-label="Mean training loss by optimizer step">'
    ]
    low = min([0.58] + [p[2] - 0.008 for data in series for p in data])

    def y(v):
        return 126 - (v - low) * 113 / (0.72 - low)

    def x(i):
        return 40 + 320 * i / 3268

    for t in (0.7, 0.66, 0.62, 0.58, 0.54, 0.5, 0.46):
        if t < low:
            continue
        out.append(
            f'<path d="M40 {y(t)}h320" stroke="var(--border)"/><text x="3" y="{y(t) + 4}" fill="var(--soft)" font-size="11">{t:.2f}</text>'
        )
    for t in (0, 1000, 2000, 3000):
        out.append(
            f'<text x="{x(t)}" y="149" text-anchor="middle" fill="var(--soft)" font-size="11">{t:,}</text>'
        )
    for data, color in zip(series, ["base", "large"]):
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, n, v, s in data if i >= 50)
        out.append(
            f'<polyline points="{points}" fill="none" stroke="var(--{color})" stroke-width="2" stroke-linejoin="round"/>'
        )
    return "".join(out) + "</svg>"


def render():
    b, bt, bd = read("base")
    l, lt, ld = read("large")
    report = OUT / "comparison.json"
    done = (
        bd
        and ld
        and report.exists()
        and report.stat().st_mtime
        >= max((OUT / f"{s}-train.json").stat().st_mtime for s in ("base", "large"))
    )
    phase = "Complete" if done else "Evaluating" if bd and ld else "Training"
    result = ""
    if done:
        data = json.loads(report.read_text())
        result = "<section><h2>Held-out accuracy</h2><table><tr><th>Model</th><th>Original</th><th>Additional</th></tr>"
        for key, label in [
            ("distilbert", "DistilBERT"),
            ("base", "Base"),
            ("large", "Large"),
            ("mean", "Average"),
        ]:
            a, c = (data[k]["models"][key]["accuracy"] for k in ("test", "extra"))
            result += f"<tr><td>{html.escape(label)}</td><td>{a:.1%}</td><td>{c:.1%}</td></tr>"
        result += "</table><small>1,886 original pairs and 3,678 additional pairs</small></section>"
        if (OUT.parents[1] / "reward-models.html").exists():
            result += '<a style="color:var(--base);font-weight:650" href="../../reward-models.html">Read the full comparison →</a>'
    refresh = "" if done else '<meta http-equiv="refresh" content="8">'
    page = f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">{refresh}
    <title>Inkling · Reward model progress</title><style>{CSS}</style><main>
    <header><span class=label>Inkling &nbsp; / &nbsp; HH-RLHF</span><b style="color:var(--base)">● {phase}</b></header>
    <h1>Reward model fit</h1><p>104,551 preference pairs · One epoch</p>{result}{b}{l}
    <section><div class=line><h2>Training loss</h2><span><b style="color:var(--base)">Base</b> &nbsp; <b style="color:var(--large)">Large</b></span></div>
    {curve([bt, lt])}<small>Mean pairwise log loss by optimizer step</small></section>
    <footer>Updated {datetime.now().strftime("%H:%M:%S")} local time · {"Results saved" if done else "Logs update every 50 steps"}</footer></main></html>"""
    temp = PATH.with_suffix(".tmp")
    temp.write_text(page)
    temp.replace(PATH)
    return done


if __name__ == "__main__":
    while not render():
        time.sleep(5)
