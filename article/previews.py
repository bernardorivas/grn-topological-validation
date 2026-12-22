"""Render the figure guide from the numerical and standalone diagram PDFs."""

import subprocess

from . import OUTPUT

# Entries are ordered as in the article. The six page numbers refer to diagrams.pdf.
PAGES = {
    "toggle": 1, "togglegraph": 2, "errors": None, "hill-toggle": 3, "persistence": None,
    "orders": 4, "nullclines": None, "emt-network": 5, "emt-orders": 6, "markers": None,
    "readings": None,
}


def main():
    source = OUTPUT / "figures"
    dest = source / "previews"
    dest.mkdir(parents=True, exist_ok=True)
    for name, page in PAGES.items():
        pdf = source / ("diagrams.pdf" if page else name + ".pdf")
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-f", str(page or 1),
                        "-r", "180", str(pdf), str(dest / name)], check=True)
    print("Rendered the article figures and EMT network in", dest)


if __name__ == "__main__":
    main()
