"""Writing reports: a multi-page PDF per report, reproducible (no creation date, so the same
data gives the same file and rebuilds don't churn in git), with the data credit in its
metadata and its first page as a small PNG for the README."""

from collections.abc import Iterable
from itertools import chain
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from pitchline.reports.data import plain

THUMBNAIL_DPI = 60  # first pages as small PNGs for the README, rebuilt with the reports


def write(pages: Iterable[Figure], path: Path, title: str) -> Path:
    """A multi-page PDF, one figure per page, and its first page as a PNG in thumbnails/
    next to it. Pages can come one at a time (a generator): each is closed once written,
    so a long report never holds every page in memory."""
    pages = iter(pages)
    first = next(pages)
    thumbnail = path.parent / "thumbnails" / f"{path.stem}.png"
    thumbnail.parent.mkdir(parents=True, exist_ok=True)
    first.savefig(thumbnail, dpi=THUMBNAIL_DPI)
    metadata = {"Title": title, "Author": "pitchline",
                "Subject": "Data: StatsBomb open data, UEFA Euro 2024",
                "CreationDate": None}  # fmt: skip
    with PdfPages(path, metadata=metadata) as pdf:
        for fig in chain([first], pages):
            pdf.savefig(fig)
            plt.close(fig)
    return path


def slug(name: str) -> str:
    """A file name for a team or player: plain letters, lower case, underscores for spaces
    ("Unai Simón" -> "unai_simon")."""
    return plain(name).replace(" ", "_")
