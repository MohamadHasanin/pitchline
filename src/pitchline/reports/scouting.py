"""Write the scouting reports:

- the tournament report, reports/euro2024_scouting.pdf: cover (the best of each position and
  the shortlist), method, the most significant players, the ones to watch and breakouts,
  then the full 4-page profile of each shortlisted player;
- one player's full profile, for any player with 180+ minutes, found by name in any case
  and with or without accents, to reports/players/<name>.pdf, on demand (not kept in git).

    uv run python -m pitchline.reports.scouting                       # the tournament report
    uv run python -m pitchline.reports.scouting --player "Lamine Yamal" --player simon
"""

import argparse
from pathlib import Path

import pandas as pd

from pitchline.reports import context, data, player_pages, players, profile, scouting_pages
from pitchline.reports.pdf import slug, write

REPORTS_DIR = Path("reports")
PLAYERS_DIR = REPORTS_DIR / "players"
TOURNAMENT_FILE = "euro2024_scouting.pdf"


def player_report(query: str, out: Path = PLAYERS_DIR, tables=None, profiled=None) -> Path:
    """The full profile of the player `query` refers to; `tables` and `profiled` can be
    shared between reports."""
    profiled = profiled or players.build()
    name = players.find(profiled, query)
    ctx = context.build_player(name, tables, profiled)
    return write(player_pages.profile_pages(ctx), out / f"{slug(name)}.pdf",
                 f"{name}: scouting profile")  # fmt: skip


def tournament_pages(tables: dict[str, pd.DataFrame], profiled: players.Players):
    """The report's pages in order, one at a time, so they can be written as they come."""
    matches = pd.read_parquet(data.MATCHES_FILE)["match_id"]
    covered = (len(matches), data.minutes_played(matches))
    yield scouting_pages.cover_page(profiled, *covered)
    yield scouting_pages.method_page(profiled, *covered)
    yield from scouting_pages.significant_pages(profiled, *covered)
    yield from scouting_pages.watch_pages(profiled, *covered)
    for name in scouting_pages.shortlist(profiled).index:
        yield from player_pages.profile_pages(context.build_player(name, tables, profiled))


def tournament_report(out: Path = REPORTS_DIR, tables=None, profiled=None) -> Path:
    tables = tables or profile.tables()
    profiled = profiled or players.build()
    return write(tournament_pages(tables, profiled), out / TOURNAMENT_FILE,
                 "UEFA Euro 2024: scouting report")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--player", action="append",
                        help="a name, e.g. 'Lamine Yamal' or 'yamal' (repeatable); without "
                        "it, the tournament report")  # fmt: skip
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tables, profiled = profile.tables(), players.build()  # read once for every report
    if not args.player:
        print(tournament_report(args.out or REPORTS_DIR, tables, profiled))
        return
    for query in args.player:
        try:
            print(player_report(query, args.out or PLAYERS_DIR, tables, profiled))
        except ValueError as error:  # unknown, ambiguous, or too few minutes: say which
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
