"""Rapor bölümlerini (docs/rapor/01–12) tek bir HTML ve PDF'e birleştirir (v1.0 release eki, docs/YAYIN.md).

    pip install -e ".[report]"
    python -m kalori.report.build_pdf                       # → ml/runs/rapor/rapor.html (+ PDF, Chrome bulunursa)
    python -m kalori.report.build_pdf --chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

- Markdown CommonMark + tablolar olarak çözülür (markdown-it-py); GitHub'daki görünüme yakın.
- Bölümler arası bağlantılar (`[rapor 05](05-m2-geometri.md)`) belgenin içine çevrilir; depodaki diğer belgelere
  verilen bağlantılar GitHub adresine gider.
- PDF, Chrome/Chromium'un `--print-to-pdf`'iyle basılır. Çıktılar commit'lenmez (`ml/runs/`).
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
CHAPTERS = REPO / "docs" / "rapor"
OUT = REPO / "ml" / "runs" / "rapor"
GITHUB = "https://github.com/ahmetefeceyhan/calorie-tracker/blob/main/"
TITLE = "Kalori Ajanı — cihazda çalışan, kişiye uyum sağlayan kalori takibi"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Noto Sans", "DejaVu Sans", -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 18pt; margin: 0 0 8pt; page-break-before: always; border-bottom: 1px solid #ccc; padding-bottom: 4pt; }
h1.cover { page-break-before: avoid; border: none; font-size: 22pt; margin-top: 60mm; }
h2 { font-size: 13.5pt; margin: 14pt 0 6pt; }
h3 { font-size: 11.5pt; margin: 10pt 0 4pt; }
h2, h3 { page-break-after: avoid; break-after: avoid; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: "DejaVu Sans Mono", Menlo, monospace; font-size: 8.8pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f6f6f6; padding: 6pt; font-size: 8.3pt; line-height: 1.3; overflow-x: hidden;
      white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; page-break-inside: avoid; }
a { color: #0b5cad; text-decoration: none; }
.toc li { margin: 2pt 0; }
.meta { color: #555; }
"""


def chapter_files() -> list[Path]:
    return sorted(p for p in CHAPTERS.glob("[0-9][0-9]-*.md"))


def anchor(path: Path) -> str:
    return f"ch-{path.stem}"


def rewrite_links(md: str, chapters: dict[str, str]) -> str:
    """Bölüm bağlantıları → belge içi çapa; depodaki diğer dosyalar → GitHub adresi."""

    def repl(m: re.Match) -> str:
        text, target = m.group(1), m.group(2)
        if re.match(r"^[a-z]+:", target) or target.startswith("#"):
            return m.group(0)
        name, _, frag = target.partition("#")
        if name in chapters:
            return f"[{text}](#{chapters[name]})"
        resolved = (CHAPTERS / name).resolve()
        try:
            rel = resolved.relative_to(REPO)
        except ValueError:
            return m.group(0)
        if (CHAPTERS / name).suffix in {".png", ".jpg", ".svg"}:
            return m.group(0)
        return f"[{text}]({GITHUB}{rel.as_posix()}{'#' + frag if frag else ''})"

    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)", repl, md)


def strip_owner(md: str) -> str:
    """`_Sahibi: Rol C_` gibi ekip içi sahiplik satırları teslim belgesine girmez."""
    return re.sub(r"(?m)^_Sahibi:[^\n]*_\n\n?", "", md)


def render(files: list[Path]) -> str:
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    chapters = {p.name: anchor(p) for p in files}
    titles = []
    bodies = []
    for p in files:
        text = rewrite_links(strip_owner(p.read_text(encoding="utf-8")), chapters)
        title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), p.stem)
        titles.append((anchor(p), title))
        body = md.render(text)
        body = body.replace("<h1>", f'<h1 id="{anchor(p)}">', 1)
        bodies.append(body)
    toc = "\n".join(f'<li><a href="#{a}">{html.escape(t)}</a></li>' for a, t in titles)
    return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>
<base href="{CHAPTERS.as_uri()}/"><style>{CSS}</style></head>
<body>
<h1 class="cover">{html.escape(TITLE)}</h1>
<p class="meta">AID401 dönem projesi · Aralık 2026<br>Kaynak: {GITHUB.removesuffix("blob/main/")}</p>
<h2>İçindekiler</h2>
<ol class="toc">{toc}</ol>
{"".join(bodies)}
</body></html>
"""


def find_chrome(explicit: str | None) -> str | None:
    candidates = [
        explicit,
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/opt/pw-browsers/chromium",
        shutil.which("chromium"),
        shutil.which("google-chrome"),
        shutil.which("chromium-browser"),
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--chrome", help="Chrome/Chromium yolu (yoksa bilinen yerlere bakılır)")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    out_html = args.out / "rapor.html"
    out_html.write_text(render(chapter_files()), encoding="utf-8")
    print(out_html)

    chrome = find_chrome(args.chrome)
    if chrome is None:
        print("Chrome bulunamadı: PDF için HTML'yi tarayıcıda açıp 'PDF olarak kaydet' de ya da --chrome ver.")
        return
    out_pdf = args.out / "rapor.pdf"
    subprocess.run(
        [
            chrome,
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            out_html.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    print(out_pdf)


if __name__ == "__main__":
    main()
