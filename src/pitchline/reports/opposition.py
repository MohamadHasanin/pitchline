"""Write the two reports for each team asked for:

- <team>_analysis.pdf, the team analysis: cover (record, matches, profile) and the
  descriptive pages, with no conclusions drawn;
- <team>_opposition.pdf, the opposition report: summary (headline findings, how to beat
  them), the full profile (a verdict on every measure), then the same descriptive pages as
  the evidence.

    uv run python -m pitchline.reports.opposition --team England --team Spain
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from pitchline.reports import (
    chances,
    context,
    findings,
    front,
    in_possession,
    out_of_possession,
    profile,
    set_pieces,
)

REPORTS_DIR = Path("reports")
THUMBNAIL_DPI = 60  # first pages as small PNGs for the README, rebuilt with the reports
DEFAULT_TEAMS = ("England", "Spain")


def evidence(ctx: context.Context) -> list:
    """The descriptive pages, in the order of a match: with the ball, without it, chances,
    set pieces and game state."""
    return [
        in_possession.build_up_page(ctx),
        in_possession.progression_page(ctx),
        out_of_possession.page(ctx),
        chances.page(ctx),
        set_pieces.page(ctx),
    ]


def analysis_pages(ctx: context.Context) -> list:
    return [front.cover_page(ctx), *evidence(ctx)]


def opposition_pages(ctx: context.Context) -> list:
    chosen, beat = findings.findings(ctx.profile, ctx.team)
    rows = findings.full_profile(ctx.profile, ctx.team)
    return [front.summary_page(ctx, chosen, beat), *front.profile_pages(ctx, rows),
            *evidence(ctx)]  # fmt: skip


def write(pages: list, path: Path, title: str) -> Path:
    """A multi-page PDF, one figure per page, with the data credit in its metadata, and its
    first page as a PNG in thumbnails/ next to it."""
    thumbnail = path.parent / "thumbnails" / f"{path.stem}.png"
    thumbnail.parent.mkdir(parents=True, exist_ok=True)
    pages[0].savefig(thumbnail, dpi=THUMBNAIL_DPI)
    # no creation date: the same data gives the same file, so rebuilds don't churn in git
    metadata = {"Title": title, "Author": "pitchline",
                "Subject": "Data: StatsBomb open data, UEFA Euro 2024",
                "CreationDate": None}  # fmt: skip
    with PdfPages(path, metadata=metadata) as pdf:
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    return path


def slug(team: str) -> str:
    return team.lower().replace(" ", "_")


def reports(team: str, out: Path = REPORTS_DIR, tables=None) -> list[Path]:
    """Both reports for one team (any case); `tables` can be shared between teams."""
    ctx = context.build(team, tables)
    return [
        write(analysis_pages(ctx), out / f"{slug(ctx.team)}_analysis.pdf",
              f"{ctx.team}: team analysis"),
        write(opposition_pages(ctx), out / f"{slug(ctx.team)}_opposition.pdf",
              f"{ctx.team}: opposition report"),
    ]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--team", action="append", help="a team name, e.g. Spain (repeatable)")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    tables = profile.tables()  # the same for every team: read once
    for team in args.team or DEFAULT_TEAMS:
        for path in reports(team, args.out, tables):
            print(path)


if __name__ == "__main__":
    main()
