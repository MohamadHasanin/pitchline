"""Write scouting reports. For now, one player's full profile (4 pages), for any player
with 180+ minutes, found by name in any case and with or without accents:

    uv run python -m pitchline.reports.scouting --player "Lamine Yamal" --player simon

Player reports are written to reports/players/<name>.pdf, on demand (not kept in git).
"""

import argparse
from pathlib import Path

from pitchline.reports import context, player_pages, players, profile
from pitchline.reports.pdf import slug, write

PLAYERS_DIR = Path("reports") / "players"


def player_report(query: str, out: Path = PLAYERS_DIR, tables=None, profiled=None) -> Path:
    """The full profile of the player `query` refers to; `tables` and `profiled` can be
    shared between reports."""
    profiled = profiled or players.build()
    name = players.find(profiled, query)
    ctx = context.build_player(name, tables, profiled)
    return write(player_pages.profile_pages(ctx), out / f"{slug(name)}.pdf",
                 f"{name}: scouting profile")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--player",
        action="append",
        required=True,
        help="a name, e.g. 'Lamine Yamal' or 'yamal' (repeatable)",
    )
    parser.add_argument("--out", type=Path, default=PLAYERS_DIR)
    args = parser.parse_args()
    tables, profiled = profile.tables(), players.build()  # read once for every player
    for query in args.player:
        try:
            print(player_report(query, args.out, tables, profiled))
        except ValueError as error:  # unknown, ambiguous, or too few minutes: say which
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
