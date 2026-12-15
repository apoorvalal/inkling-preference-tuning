"""Validate figures and the local offline explorer against the source tables."""

import csv
import math
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader((ROOT / "correlations.csv").open()))
    r = {
        (z["tag"], z["rm"]): z
        for z in rows
        if z["origin"] == "all"
        and z["horizon"] == "16"
        and z["source"] != "interpolation"
    }
    assert len(r) == 110 and len(rows) == 60 * 4 * 3 * 2
    assert sum(float(x["kl"]) <= 0.55659 for x in r.values()) == 68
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
        tab = browser.new_page(viewport={"width": 1240, "height": 1150}, offline=True)
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.goto((ROOT / "index.html").as_uri())
        assert not errors, errors

        def count(sel, n):
            k = tab.locator(sel).count()
            assert k == n, (sel, k, n, errors)

        count("#zoom .point", 68)
        count("#full .point", 110)
        count("#gaps tbody tr", 7)
        count("#rows tbody tr", 55)
        for name, span in [("zoom", 0.6), ("full", 5)]:
            coords = tab.locator("#" + name + " .point").evaluate_all("""points=>points.map(p=>{
                const svg=p.closest("svg"),u=p.querySelector(".ring"),t=[...svg.querySelectorAll("text")].filter(c=>c.getAttribute("text-anchor")==="end");
                return [p.dataset.tag,p.dataset.rm,+u.getAttribute('cx'),+u.getAttribute('cy'),svg.viewBox.baseVal.width,
                      ...[t[0],t.at(-1)].flatMap(x=>[Number(x.textContent.replace('−','-')),+x.getAttribute('y')-4])];
            })""")
            for tag, rm, x, y, w, low, b, high, t in coords:
                row = r[tag, rm]
                assert math.isclose(
                    (x - 49) * span / (w - 13 - 49), float(row["kl"]), abs_tol=1e-6
                )
                assert math.isclose(
                    low + (b - y) * (high - low) / (b - t),
                    float(row["rho"]),
                    abs_tol=1e-6,
                )
        tab.screenshot(path="/tmp/inkling-kl-check.png", full_page=True)
        tab.locator('#full [data-tag="dpo4k"][data-rm="4k"]').focus()
        tab.keyboard.press("Enter")
        assert "DPO 4k" in tab.locator("#readout").inner_text()
        tab.select_option("#focus", "104k")
        count("#full .point", 38)
        tab.check("#equal")
        count("#full .point", 42)
        tab.check("#unc")
        tab.select_option("#origin", "eos")
        tab.select_option("#horizon", "8")
        tab.select_option("#mode", "_sft_tau")
        assert (
            tab.locator("#contrasts").is_hidden()
            and "55 prefixes" in tab.locator("#sample").inner_text()
        )
        tab.select_option("#mode", "_sft_p")
        tab.locator('[data-arm="dpo104k"]').click()
        count("#full .point", 18)
        tab.click("#reset")
        count("#full .point", 110)
        tab.select_option("#left", "human")
        tab.select_option("#right", "ppo104k")
        count("#gaps tbody tr", 7)
        for width in [742, 390, 1280]:
            tab.set_viewport_size({"width": width, "height": 980})
            tab.wait_for_timeout(300)
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
            count("#full .point", 110)
            if width == 742:
                tab.screenshot(path="/tmp/inkling-kl-742.png", full_page=True)
        assert not errors, errors
        browser.close()
    print(
        "Validated default plot coordinates, policy filters, pinned selection, estimates, paired comparisons, and layout."
    )


if __name__ == "__main__":
    main()
