"""Build REPORT.pdf from report/report.md and the figures next to it.

  pip install markdown weasyprint   # only needed for this script
  python report/build_pdf.py        # -> REPORT.pdf (A4; prints the page count)
"""
import os
import re
from pathlib import Path

import markdown
import matplotlib
import weasyprint

HERE = Path(__file__).parent
FONTS = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"  # STIX ships with matplotlib

CSS = f"""
@font-face {{ font-family: STIX; src: url('file://{FONTS}/STIXGeneral.ttf'); }}
@font-face {{ font-family: STIX; font-weight: bold; src: url('file://{FONTS}/STIXGeneralBol.ttf'); }}
@font-face {{ font-family: STIX; font-style: italic; src: url('file://{FONTS}/STIXGeneralItalic.ttf'); }}
@font-face {{ font-family: STIX; font-weight: bold; font-style: italic; src: url('file://{FONTS}/STIXGeneralBolIta.ttf'); }}
@page {{ size: A4; margin: 1.5cm 1.7cm; @bottom-center {{ content: counter(page); font: 8pt STIX; color: #59636e; }} }}
body {{ font-family: STIX; font-size: 10.5pt; line-height: 1.28; color: #1f2328; text-align: justify; }}
h1 {{ font-size: 15pt; margin: 0 0 6px; }}
h2 {{ font-size: 11.5pt; margin: 9px 0 3px; border-bottom: 0.5px solid #c8ccd1; }}
p {{ margin: 3px 0; }}
ul, ol {{ margin: 2px 0 3px; padding-left: 18px; }} li {{ margin: 1px 0; }}
code {{ font-family: 'DejaVu Sans Mono'; font-size: 8pt; }}
img.fig {{ display: block; width: 74%; margin: 4px auto; }} img.small {{ width: 80%; }}
table {{ border-collapse: collapse; font-size: 9.5pt; margin: 4px auto; }}
th, td {{ padding: 1px 8px; border-bottom: 0.5px solid #c8ccd1; }} th {{ border-bottom: 1px solid #59636e; }}
"""


def _list_breaks(text: str) -> str:
    """Python-Markdown needs a blank line before a list (GitHub does not); add it."""
    out, prev = [], ""
    for line in text.splitlines():
        item = re.match(r"(- |\d+\. )", line)
        if item and prev.strip() and not re.match(r"(- |\d+\. )", prev):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def main() -> None:
    text = _list_breaks((HERE / "report.md").read_text())
    html = markdown.markdown(text, extensions=["tables", "sane_lists"])
    doc = weasyprint.HTML(string=f"<style>{CSS}</style>{html}", base_url=str(HERE) + os.sep).render()
    out = HERE.parent / "REPORT.pdf"
    doc.write_pdf(out)
    print(out, "pages:", len(doc.pages))


if __name__ == "__main__":
    main()
