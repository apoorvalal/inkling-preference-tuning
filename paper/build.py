"""Build the print and web editions from the same Quarto manuscript."""

from pathlib import Path
from io import BytesIO
import os, re, subprocess, sys, json, shutil
from base64 import b64encode
from zipfile import ZipFile
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from figures import ROOT, heat, paths, scatter, panel, obj

os.chdir(ROOT)
Q = os.getenv("QUARTO") or shutil.which("quarto") or "quarto"
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "tmp/quarto-cache"))
T = Path("tmp/pdfs")
T.mkdir(parents=True, exist_ok=True)
dest = Path("output/pdf")
dest.mkdir(parents=True, exist_ok=True)


def print_source():
    s = Path("collapse.qmd").read_text()
    front, s = s.split("\n---\n", 1)
    # Use the same title and author in the print edition as in Quarto's HTML.
    template = T / "byline.tex"
    template.write_text(r"""\newcommand{\papertitle}{$title$}
\newcommand{\papersubtitle}{$subtitle$}
\newcommand{\paperauthor}{$for(author)$$author$$sep$, $endfor$}
""")
    subprocess.run(
        [
            Q,
            "pandoc",
            "-f",
            "markdown",
            "-t",
            "latex",
            "--template",
            str(template),
            "-o",
            str(T / "metadata.tex"),
        ],
        input=front + "\n---\n\n",
        text=True,
        check=True,
    )
    s = re.sub(
        r'^::: \{\.content-visible when-format="html"\}.*?^:::\s*\n:::\n',
        "",
        s,
        flags=re.M | re.S,
    )
    assert "reply-reader" not in s and "# Appendix A." in s

    def div(m):
        style = m[1]
        inner = m[2]
        if style == "voices":
            inner = inner.replace("<br>", r"`\newline`{=latex}")
        if style in ("note", "capline", "abstracttext"):
            return "START" + style.upper() + " " + inner.strip() + " ENDBLOCK\n"
        return "\n" + inner + "\n"

    s = re.sub(r"^::: \{\.(\w+)\}\n(.*?)\n:::\s*$", div, s, flags=re.M | re.S)
    # TeX gets straight quotation marks inside the verbatim JSON examples.
    raw = subprocess.run(
        [
            Q,
            "pandoc",
            "-f",
            "markdown-smart-implicit_figures",
            "-t",
            "latex",
            "--wrap=none",
        ],
        input=s,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    (T / "from-pandoc.tex").write_text(raw)
    raw = raw.replace(r"\textquotesingle ", "'").replace(r"\textquotesingle{}", "'")
    raw = raw.replace(
        r'\{"city": "Nairobi", "country": "Kenya"\}',
        r"\{\textquotedbl{}city\textquotedbl{}: \textquotedbl{}Nairobi\textquotedbl{}, \textquotedbl{}country\textquotedbl{}: \textquotedbl{}Kenya\textquotedbl{}\}",
    )
    for key, command in [
        ("NOTE", r"\note"),
        ("CAPLINE", r"\headnote"),
        ("ABSTRACTTEXT", r"\abstractblock"),
    ]:
        raw = re.sub(
            r"START" + key + r" (.*?) ENDBLOCK",
            lambda m: command + "{" + m[1] + "}",
            raw,
        )
    raw = re.sub(
        r"\\includegraphics\[.*?\]\{figures/(\w+).png\}",
        lambda m: r"\art{figures/" + m[1] + ".pdf}",
        raw,
    )

    def tab(m):
        hdr, body = m[1].strip(), m[2].strip()
        hdr = re.sub(r"\\begin\{minipage\}.*?\n(.*?)\n\\end\{minipage\}", r"\1", hdr)
        names = hdr.removesuffix(r"\\").strip().split(" & ")
        n = len(names)
        voices = names[0] == "Inkling Base"
        titles = " & ".join(r"\textbf{" + t + "}" for t in names) + r" \\"
        if voices:
            col = (
                r">{\raggedright\arraybackslash}p{\dimexpr(\linewidth-"
                + str(10 * (n - 1))
                + r"pt)/"
                + str(n)
                + r"\relax}"
            )
            fmt = "@{}" + n * col + "@{}"
            return (
                r"{\sffamily\fontsize{9.45}{11.3}\selectfont\color{ink}\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.08}"
                + r"\par\noindent\begin{tabular}{"
                + fmt
                + "}\n"
                + r"\hline\noalign{\vskip2pt}"
                + titles
                + r"\noalign{\vskip2pt}\hline\noalign{\vskip3pt}"
                + "\n"
                + body
                + r"\noalign{\vskip2pt}\hline\end{tabular}\par}"
            )
        fmt = r"@{\extracolsep{\fill}}l" + "r" * (n - 1) + "@{}"
        return (
            r"{\sffamily\small\setlength{\tabcolsep}{3pt}\par\noindent\begin{tabular*}{\linewidth}{"
            + fmt
            + "}\n"
            + r"\hline "
            + titles
            + r"\hline"
            + "\n"
            + body
            + r"\hline\end{tabular*}\par}"
        )

    raw, count = re.subn(
        r"\{\\def\\LTcaptype.*?\\toprule\\noalign\{\}\n(.*?)\n\\midrule.*?\\endlastfoot\n(.*?)\n\\end\{longtable\}\n\}",
        tab,
        raw,
        flags=re.S,
    )
    assert count == 22, count
    raw = raw.replace(
        r"\section{References}",
        r"\section{References}\setlength{\parskip}{8pt}\small\raggedright",
    )
    assert "ENDBLOCK" not in raw and not re.search(r"\\begin\{longtable\}", raw)
    (T / "content.tex").write_text(raw)


def print_pdf():
    print_source()
    cmd = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-output-directory=tmp/pdfs",
        "style.tex",
    ]
    for _ in range(2):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            print(p.stdout[-1600:])
            raise SystemExit(p.returncode)
    log = (T / "style.log").read_text()
    print(
        "\n".join(
            l for l in log.splitlines() if "Overfull" in l or "Missing character" in l
        )
    )
    doc = PdfReader(T / "style.pdf")
    writer = PdfWriter(clone_from=doc)
    buff = BytesIO()
    c = Canvas(buff, pagesize=(612, 792), invariant=1)
    for n, page in enumerate(doc.pages, 1):
        c.setFillColor(HexColor("#00695F"))
        c.setFont("PlexB", 8.6)
        c.drawString(81, 747, doc.metadata.title.upper() if n > 1 else "WORKING PAPER")
        c.setFont("Plex", 9)
        c.setFillColor(HexColor("#465E68"))
        c.drawRightString(
            531, 747, "13 December 2026" if n == 1 else doc.metadata.author
        )
        c.setLineWidth(0.5)
        c.setStrokeColor(HexColor("#9AB6B3"))
        c.line(81, 739, 531, 739)
        c.line(81, 58, 531, 58)
        c.setFont("Plex", 8.8)
        c.drawString(81, 42, "Inkling 2 Mini Base     /     Anthropic HH-RLHF")
        c.setFont("PlexB", 9)
        c.drawRightString(531, 42, str(n))
        c.showPage()
    c.save()
    buff.seek(0)
    layer = PdfReader(buff)
    for p, l in zip(writer.pages, layer.pages):
        p.merge_page(l)
    writer.write(dest / "collapse.pdf")
    print(len(doc.pages), "pages")


def embed_assets():
    """Package Quarto's default renderer with its own webfonts for offline use."""
    f = ROOT / "collapse.html"
    page = f.read_text()
    url = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml-full.js"
    if url not in page:
        return
    with ZipFile("mathjax-3.2.2.zip") as assets:
        script = assets.read("tex-chtml-full.js").decode()

        def font(m):
            return "data:font/woff;base64," + b64encode(assets.read(m[1])).decode()

        script = re.sub(r"%%URL%%/(MathJax_[\w-]+\.woff)", font, script)
    page = page.replace(
        url, "data:text/javascript;base64," + b64encode(script.encode()).decode()
    )
    # ES6 is built into the browsers used by the reader.
    page = page.replace(
        '<script src="https://cdnjs.cloudflare.com/polyfill/v3/polyfill.min.js?features=es6"></script>',
        "",
    )
    f.write_text(page)


def html():
    content = Path("reader-template.html").read_text()
    cfg = obj("prefixes")["prefixes"]
    objdata = [
        dict(
            text=cfg[r["id"] - 1]["text"],
            id=r["id"],
            mode=r["mode"],
            draw=r["draw"],
            a={k: [v["reply"], v["stop"]] for k, v in r["responses"].items()},
        )
        for r in panel
    ]
    encoded = (
        json.dumps(objdata, ensure_ascii=True, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    Path("explorer.html").write_text(content.replace("PANELDATA", encoded))
    subprocess.run([Q, "render", "collapse.qmd", "--to", "html", "--quiet"], check=True)
    embed_assets()


if __name__ == "__main__":
    if "--web-only" not in sys.argv:
        heat()
        paths()
        scatter()
        print_pdf()
    if "--print-only" not in sys.argv:
        html()
