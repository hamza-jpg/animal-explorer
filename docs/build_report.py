"""Build report.pdf from docs/report.md.

Needs pandoc and Google Chrome or Chromium (not Python packages):

    python docs/build_report.py --chrome /path/to/chrome
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", default="chromium", help="Chrome or Chromium program")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "report.html"
        pandoc = ["pandoc", "report.md", "-s", "--embed-resources", "-c", "report.css"]
        pandoc += ["--toc", "--toc-depth=2"]
        subprocess.run([*pandoc, "-o", str(html)], cwd=DOCS, check=True)
        pdf = DOCS.parent / "report.pdf"
        chrome = [args.chrome, "--headless", "--no-sandbox", "--no-pdf-header-footer"]
        chrome.append("--generate-pdf-document-outline")
        subprocess.run([*chrome, f"--print-to-pdf={pdf}", html.as_uri()], check=True)
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
