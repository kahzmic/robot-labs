"""Put your plots into a lab report: python -m common.report 1

Reads reports/lab-01-*.pdf and writes a copy that ends in "-with-plots.pdf". Your original file
does not change, so you can run this again after new experiments.
"""
import sys
from pathlib import Path

import pymupdf

from common.utils import RUNS_DIR

PREFIX = "plot__"


def add_plots(source: Path, target: Path) -> None:
    document = pymupdf.open(source)
    for page in document:
        boxes = [(w.field_name.removeprefix(PREFIX), w.rect, w.xref) for w in page.widgets()
                 if w.field_name.startswith(PREFIX)]
        for name, rect, xref in boxes:
            image = RUNS_DIR / name
            if not image.exists():
                print(f"no plot yet: {image}")
                continue
            page.delete_widget(page.load_widget(xref))
            page.draw_rect(rect, color=None, fill=(1, 1, 1))
            page.insert_image(rect, filename=image, keep_proportion=True)
            print(f"added {image}")
    document.save(target, garbage=3, deflate=True)
    print(f"saved {target}")


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit("usage: python -m common.report LAB_NUMBER")
    matches = [p for p in Path("reports").glob(f"lab-{int(sys.argv[1]):02d}-*.pdf")
               if not p.stem.endswith("-with-plots")]
    if len(matches) != 1:
        sys.exit(f"expected one report for lab {sys.argv[1]} in reports/, found {len(matches)}")
    add_plots(matches[0], matches[0].with_name(matches[0].stem + "-with-plots.pdf"))


if __name__ == "__main__":
    main()
