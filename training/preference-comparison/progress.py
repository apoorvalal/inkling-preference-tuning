"""Local progress for the Inkling policy comparison. No server required."""

import json
import re
import time
from datetime import datetime
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"
PHASES = [
    ("cache", "original", "Numerical check", "B60 · 24 pairs"),
    ("cache", "features", "Frozen Inkling states", "B60 · 4,790 pairs"),
    ("reward", "reward", "Matched reward model", "RTX 5070 · 4,096 pairs"),
    ("dpo", "dpo", "Direct preference optimization", "4,096 human comparisons"),
    ("ppo", "round", "PPO with two reward models", "Matched and full datasets"),
    ("match", "match", "Match distance from SFT", "256 calibration prompts"),
    ("judge", "judge", "Human preference test", "438 held-out pairs"),
    ("sample", "sample", "Paired generation", "128 questions · 4 policies"),
    (
        "judges",
        "judges",
        "Score generated answers",
        "Two held-out judges and two PPO reward models",
    ),
]


def update():
    parts = []
    for log, tag, title, desc in PHASES:
        path = OUT / (log + ".log")
        full = path.read_text(errors="replace") if path.exists() else ""
        events = re.findall(
            r"^" + tag + r" (\d+)/(\d+) elapsed=([\d.]+)s", full, re.MULTILINE
        )
        i, n, t = map(float, events[-1] if events else ("0", "1", "0"))
        state = "Waiting"
        if i > 0 and i < n:
            estimate = max(0, t * (n - i) / i)
            state = f"{i:,.0f} / {n:,.0f} · {i / n:.0%}"
            if estimate > 90:
                state += f" · ~{round(estimate / 60)} min left"
        if i == n:
            state = "Done"
        if "Traceback" in full[-1600:] and i < n:
            state = "Checking log"
        parts.append(
            f'<section class="{"active" if 0 < i < n else ""}"><header><b>{escape(title)}</b><span>{state}</span></header><small>{desc}</small><div class="bar"><div style="width:{100 * i / n:.2f}%"></div></div></section>'
        )
    final = OUT / "summary.json"
    done = final.exists()
    result = ""
    if done:
        stats = json.loads(final.read_text())
        result = "<h2>Human preference test</h2><small>Share of pairs where the human choice gained odds relative to SFT</small>"
        for k, title in (
            ("dpo", "DPO"),
            ("ppo", "Matched PPO"),
            ("ppo_full", "Full-data PPO"),
        ):
            result += f"<header><b>{title}</b><span>{stats['arms'][k]['accuracy']:.1%}</span></header>"
        if (OUT.parent / "comparison.html").is_file():
            result += '<p><a href="../comparison.html">Open comparison →</a></p>'
    refresh = "" if done else '<meta http-equiv="refresh" content="9">'
    page = f"""<!doctype html><html lang=en><meta charset=utf-8>{refresh}<meta name=viewport content="width=device-width, initial-scale=1"><title>Inkling · PPO vs DPO</title>
<style>:root{{color-scheme:light dark;--bg:#f8faf9;--ink:#102e2c;--sub:#516662;--accent:#016b5c;--rule:#dce6e2;--hot:#544fb8}}@media(prefers-color-scheme:dark){{:root{{--bg:#131a19;--ink:#e1ece8;--sub:#a7bcb6;--accent:#62d4b6;--hot:#acaafe;--rule:#2b3836}}}}
body{{font:14px/1.45 system-ui;margin:0;background:var(--bg);color:var(--ink);font-variant-numeric:tabular-nums}}
main{{padding:clamp(14px,4vw,32px);max-width:660px;margin:auto}}header{{display:flex;justify-content:space-between;gap:4px;flex-wrap:wrap;align-items:baseline}}h1{{margin:.5rem 0 .15rem;font-size:26px;letter-spacing:-.04em}}h2{{font-size:18px;margin:.9rem 0 .12rem}}p,small{{color:var(--sub)}}b{{font-weight:630}}span,a{{color:var(--accent)}}section{{margin:17px 0}}small{{display:block;font-size:12px;margin:1px 0 6px}}.bar{{height:6px;border-radius:6px;background:var(--rule);overflow:hidden}}.bar div{{height:100%;background:var(--accent)}}.active span{{color:var(--hot)}}.active .bar div{{background:var(--hot)}}hr{{border:none;border-top:1px solid var(--rule);margin:18px 0}}</style>
<main><header><b>INKLING &nbsp; / &nbsp; HH-RLHF</b><span>{"Complete" if done else "● Running"}</span></header>
<h1>PPO vs. DPO</h1><small>Same starting policy · Rank 32 · Matched KL</small>{result}<hr>{"".join(parts)}
<small>Updated {datetime.now().strftime("%H:%M:%S")} local time</small></main></html>"""
    tmp = OUT / "panel.tmp"
    tmp.write_text(page)
    tmp.replace(OUT / "progress.html")
    return done


if __name__ == "__main__":
    while not update():
        time.sleep(5)
