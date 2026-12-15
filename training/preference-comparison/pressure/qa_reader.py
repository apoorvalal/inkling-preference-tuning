"""Exercise a local copy of the reader in an isolated, offline Chromium context."""

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

source = Path(sys.argv[1] if len(sys.argv) > 1 else "reader.html").resolve()
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        headless=True,
        executable_path="/usr/bin/google-chrome",
        args=["--disable-gpu", "--disable-background-networking"],
    )
    ctx = browser.new_context(viewport={"width": 1120, "height": 780}, offline=True)
    page = ctx.new_page()
    errs = []
    page.on("pageerror", lambda error: errs.append(str(error)))
    page.set_default_timeout(2500)
    page.goto(source.as_uri())
    assert not errs, errs

    def click(k):
        page.locator("#" + k).click()
        assert not errs, errs

    def select(k, v):
        page.select_option("#" + k, v)
        assert not errs, errs

    def widthcheck():
        width = page.evaluate(
            "()=>[document.documentElement.clientWidth,document.documentElement.scrollWidth]"
        )
        assert width[0] == width[1], width

    def shot(k):
        if "QA_DIR" in os.environ:
            page.screenshot(path=str(Path(os.environ["QA_DIR"]) / (k + ".png")))

    def shown():
        return page.locator("#answers h3").all_text_contents()

    assert shown() == ["PPO · 4k", "DPO · 4k"], shown()
    shot("desktop")
    click("exact")
    assert "Human:" in page.locator("#literal").inner_text()
    click("exact")
    click("blind")
    assert shown() == ["Reply A", "Reply B"]
    click("reveal")
    assert sorted(shown()) == ["DPO · 4k", "PPO · 4k"]
    click("next")
    assert shown() == ["Reply A", "Reply B"]
    click("blind")
    click("equal")
    click("two")
    select("pair", "matrix")
    assert len(shown()) == 4
    click("star")
    select("filter", "star")
    assert page.locator("#jump option").count() == 1
    click("star")
    assert page.locator("#noData").is_visible()
    select("filter", "search")
    page.fill("#query", "absent_sample_18jpy54")
    assert page.locator("#noData").is_visible()
    page.fill("#query", "")
    assert page.locator("#jump option").count() == 64
    select("filter", "raw")
    assert page.locator("#jump option").count() == 32
    click("more")
    assert page.locator("#all article").count() == 124
    click("more")
    select("filter", "all")
    select("pair", "custom")
    select("left", "human")
    select("right", "base")
    assert shown() == ["DPO · human", "Inkling Base"]
    select("pair", "full")
    select("jump", "33")
    page.reload()
    assert (
        page.locator("#prompt").text_content()
        == "> first day at unlimited flops factory"
    )
    assert page.locator("#two").get_attribute("aria-pressed") == "true"
    assert shown() == ["PPO · 104k", "DPO · 104k"]
    for width in (1120, 700, 490, 360, 320):
        page.set_viewport_size({"width": width, "height": 860})
        widthcheck()
        if width == 490:
            shot("mobile")
        click("statTab")
        click("raw")
        assert page.locator("#styleTable tbody tr").count() == 7
        widthcheck()
        if width == 1120:
            shot("patterns")
        click("noteTab")
        widthcheck()
        click("readTab")
        widthcheck()
    ctx.close()
    browser.close()
    assert not errs, errs
    print(
        "Reader passed. Pair presets, custom selection, blind mode, stars, links, all views and five widths."
    )
