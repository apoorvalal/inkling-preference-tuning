"""Proof the rendered equations and the embedded reader in Chrome."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import re, json, os

root = Path(__file__).resolve().parent
(root / "tmp/pdfs").mkdir(parents=True, exist_ok=True)
panel = [json.loads(l) for l in (root / "data/paired.jsonl").read_text().splitlines()]
norm = lambda s: (
    " ".join(s.strip().split()).replace("’", "'").replace("“", '"').replace("”", '"')
)
models = {
    "Inkling Base": "base",
    "Supervised": "sft",
    "PPO 4k": "ppo4k",
    "PPO 104k": "ppo104k",
    "Human DPO": "human",
    "DPO 4k": "dpo4k",
    "DPO 104k": "dpo104k",
}
with sync_playwright() as pw:
    b = pw.chromium.launch(
        executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"),
        headless=True,
        args=["--disable-dev-shm-usage"],
    )
    page = b.new_page(viewport={"width": 1340, "height": 900}, offline=True)
    page.route(re.compile(r"^https?://"), lambda route: route.abort())
    errors = []
    web = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request", lambda r: web.append(r.url) if r.url.startswith("http") else None
    )
    page.goto((root / "collapse.html").as_uri(), wait_until="load")
    page.on("requestfailed", lambda r: print(r.url[:120], r.failure))
    page.wait_for_function(
        "document.querySelector('main .math.display mjx-container') !== null",
        timeout=12000,
    )
    page.evaluate(
        "async () => {await MathJax.startup.promise;await document.fonts.ready;}"
    )
    print("errors", errors, "external", str(web)[:250])
    assert not errors and not web
    assert page.locator("nav#TOC, #toc-title").count() == 0
    assert page.locator("#choose-prompt option").count() == 64
    assert (
        page.locator("main .voices").count() == page.locator(".readmore").count() == 16
    )
    assert page.locator("main img").count() == 3
    assert page.locator("main .math.display mjx-container").count() == 7
    assert (
        page.locator("main .math mjx-container").count()
        == page.locator("main .math").count()
    )
    assert not page.locator("main mjx-merror").count()
    assert page.evaluate(
        "Array.from(document.fonts).some(f => f.family.startsWith('MJX') && f.status==='loaded')"
    )
    print("Equations rendered", page.locator("main .math mjx-container").count())
    assert page.locator("main").evaluate(
        'el=>[...el.querySelectorAll("img")].every(i=>i.naturalWidth>1000)'
    )
    assert "newpage" not in page.locator("main").inner_text()
    page.screenshot(path=str(root / "tmp/pdfs/first.png"))
    page.locator("main .voices").nth(2).screenshot(
        path=str(root / "tmp/pdfs/voices.png")
    )
    for i, pid in enumerate(
        [4, 21, 28, 12, 26, 50, 50, 17, 17, 1, 1, 33, 29, 32, 10, 49]
    ):
        tab = page.locator("main .voices").nth(i)
        cols = tab.locator("th").all_text_contents()
        cells = tab.locator("td").all_text_contents()
        assert cols[0] == "Inkling Base" and len(cols) == len(cells)
        for key, excerpt in zip(cols, cells):
            nm = models[key.split(",")[0]] + ("-equal" if "," in key else "")
            text = norm(panel[pid - 1]["responses"][nm]["reply"])
            sample = norm(excerpt)
            if sample == "[End token]":
                assert not text and panel[pid - 1]["responses"][nm]["stop"] == "eos"
            elif sample.endswith("…"):
                assert text.startswith(sample[:-1].strip()), (key, sample, text)
            else:
                assert text == sample, (key, sample, text)
        page.locator(".readmore").nth(i).evaluate("el=>el.click()")
        assert int(page.locator("#choose-prompt").input_value()) == pid
        assert page.locator("#choose-fit").input_value() == (
            "-equal" if pid == 10 else ""
        )
        assert page.locator(".answers>div").count() == (2 if i < 5 else 3)
        if i < 5:
            assert cols == ["Inkling Base", "Supervised"]
            for j in (1, 2):
                page.locator("#choose-draw").select_option(str(j))
                for col, arm in enumerate(["base", "sft"]):
                    actual = page.locator(".answers>div>div").nth(col).text_content()
                    assert actual == (
                        panel[pid - 1 + (j - 1) * 64]["responses"][arm]["reply"]
                        or "⟨empty⟩"
                    )
    print("All base and fine-tune excerpts agree with original first draws.")
    data = json.loads(page.locator("#replyjson").text_content())
    for a, batch in zip(data, panel, strict=True):
        assert a["id"] == batch["id"] and a["draw"] == batch["draw"]
        assert all(
            a["a"][k] == [v["reply"], v["stop"]] for k, v in batch["responses"].items()
        )
    for w in [1340, 390]:
        page.set_viewport_size({"width": w, "height": 900})
        page.locator(".readmore").first.evaluate("el=>el.click()")
        assert not page.locator("#right-model").is_visible()
        page.locator("#reply-reader").screenshot(
            path=str(root / f"tmp/pdfs/pair{w}.png")
        )
        page.locator("#show-third").check()
        assert page.locator("#right-model").is_visible()
        page.locator("#choose-prompt").select_option("17")
        page.locator("#choose-draw").select_option("2")
        page.locator("#choose-fit").select_option("-equal")
        page.locator("#left-model").select_option("dpo4k")
        page.locator("#right-model").select_option("human")
        page.locator(".rdfooter .next").click()
        page.locator(".rdfooter .prev").click()
        for col, key in enumerate(["base", "dpo4k-equal", "human-equal"]):
            v = page.locator(".answers>div>div").nth(col).text_content()
            assert v == panel[80]["responses"][key]["reply"]
        page.locator("#reply-reader").screenshot(
            path=str(root / f"tmp/pdfs/reader{w}.png")
        )
        print("width", w, page.evaluate("document.documentElement.scrollWidth"))
        if w == 390:
            print(
                page.evaluate(
                    """[...document.querySelectorAll("main p,main section,main .tblwrap,main .voices")].filter(el=>el.getBoundingClientRect().right>391||el.scrollWidth>el.clientWidth+1&&getComputedStyle(el).overflowX==="visible").map(el=>[el.tagName,el.className,el.clientWidth,el.scrollWidth,el.innerText.slice(0,45)]).slice(0,12)"""
                )
            )
        if w == 1340:
            page.locator("main .math.display mjx-container").nth(2).screenshot(
                path=str(root / "tmp/pdfs/math.png")
            )
        assert page.evaluate(
            "document.documentElement.scrollWidth<=window.innerWidth+1"
        )
    assert not errors, errors
    b.close()
print("All 1,536 responses, 16 excerpt links, math, figures and controls verified.")
