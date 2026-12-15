"""Check local browser interaction and compare the chart coordinates to the effect table."""

import csv
import math
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def test():
    tab = list(csv.DictReader((ROOT / "effects.csv").open()))
    assert len(tab) == 6480
    assert all(0 < float(t["eos_probability"]) <= 1 for t in tab)
    for r in tab:
        for rm in ["4k", "104k"]:
            tau = (
                float(r["stop_" + rm])
                - sum(float(r[f"draw_{k}_{rm}"]) for k in (1, 2, 3)) / 3
            )
            assert math.isclose(float(r["effect_" + rm]), tau, abs_tol=1e-7)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
            ],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 1070}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((ROOT / "index.html").as_uri())
        assert not errors, errors
        assert page.locator(".point").count() == 2520
        for w in (1240, 742, 390):
            page.set_viewport_size({"width": w, "height": 1030})
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            ), w
            page.screenshot(path=f"/tmp/inkling-stop-{w}.png")
        page.set_viewport_size({"width": 1280, "height": 1030})
        page.locator("#browse").click()
        assert page.locator("dialog[open]").count() == 1
        page.locator("#choose").select_option("human")
        assert page.locator("dialog .more").count() == 3
        page.screenshot(path="/tmp/inkling-stop-detail.png")
        page.locator("#next").click()
        page.locator("#prev").click()
        page.locator("#close").click()
        for group, n in [("equal", 5), ("end", 7), ("all", 12)]:
            page.locator("#group").select_option(group)
            assert page.locator(".band").count() == n
            for option, size in [
                ("eos", 55),
                ("limit", 35),
                ("interior", 90),
                ("all", 180),
            ]:
                page.locator("#subset").select_option(option)
                assert page.locator(".point").count() == n * size * 2
        for h in (4, 8, 16):
            page.locator("#h").select_option(str(h))
            values = page.evaluate(
                "() => keys.flatMap(k=>active.map(i=>[k,i,tau(k,i,0),tau(k,i,1)]))"
            )
            table = {
                (t["policy"], int(t["state"])): t for t in tab if t["horizon"] == str(h)
            }
            for k, i, a, b in values:
                r = table[k, i]
                assert abs(a - float(r["effect_4k"])) < 1e-6
                assert abs(b - float(r["effect_104k"])) < 1e-6
        for axis in ("global", "linear", "local"):
            page.locator("#scale").select_option(axis)
            assert page.evaluate("""() => Array.from(document.querySelectorAll('.point')).every(el=>{
                const x=+el.getAttribute("cx"),y=+el.getAttribute("cy");
                return x>=47.99&&x<=450.01&&y>=10.99&&y<=165.01})""")
        box = page.locator(".point.p9").first.bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        assert page.locator("dialog[open]").count() == 1
        page.keyboard.press("Escape")
        for el, name in [("export", "effects.csv"), ("summary", "summary.csv")]:
            with page.expect_download() as dl:
                page.locator("#" + el).click()
            assert dl.value.path().read_text() == (ROOT / name).read_text()
        browser.close()
        assert not errors, errors
        print(
            "Offline desktop and mobile checks passed, including all scores, selectors, and CSV downloads."
        )


if __name__ == "__main__":
    test()
