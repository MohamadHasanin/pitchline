"""Everything a report's pages share, built once per subject.

`Subject` is what the shared charts (charts.py) rely on, whatever the report is about: a
name (its row in the pool's table), the team it plays for (page header and colour), the
pool's table and its places, and the matches and minutes it covers (page footer). The team
`Context` is one, the `PlayerContext` of the scouting reports another.
"""

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from pitchline.reports import data, engine, players, profile, style, templates


class Subject(Protocol):
    name: str  # its row in `profile`
    team: str  # the team it plays for, or is
    profile: pd.DataFrame  # the pool's values, one row per member
    matches: pd.DataFrame
    minutes: float

    @property
    def colour(self) -> str: ...

    def place(self, key: str) -> tuple[int, int]: ...


@dataclass
class Context:
    """A team: its name and id, the tables (without the shootout), the 24-team profile and
    places, its matches and minutes."""

    team: str  # name as in the data, e.g. "Spain"
    team_id: str
    tables: dict[str, pd.DataFrame]
    profile: pd.DataFrame  # 24 teams x 54 measures
    places: pd.DataFrame
    matches: pd.DataFrame  # the team's matches, from its side
    minutes: float

    @property
    def name(self) -> str:
        return self.team

    @property
    def colour(self) -> str:
        return style.accent(self.team)

    def of(self, table: str) -> pd.DataFrame:
        """The rows of a table done by the team."""
        t = self.tables[table]
        return t[t["team_id"] == self.team_id]

    def place(self, key: str) -> tuple[int, int]:
        """The team's place on a measure, and among how many teams."""
        return int(self.places.loc[self.team, key]), int(self.profile[key].notna().sum())


def build(name: str, tables: dict[str, pd.DataFrame] | None = None) -> Context:
    """The context for the team called `name` (any case); `tables` can be shared between
    reports, since they are the same for every team."""
    team_id, team = data.find_team(name)
    tables = tables or profile.tables()
    table = profile.profile(tables)
    matches = data.matches(team_id)
    return Context(
        team=team,
        team_id=team_id,
        tables=tables,
        profile=table,
        places=engine.places(table, profile.MEASURES),
        matches=matches,
        minutes=data.minutes_played(matches["match_id"]),
    )


@dataclass
class PlayerContext:
    """A player: who he is, his team, his family's pool (template metrics of everyone in his
    position family) and his places in it, his own matches and minutes, and the tables to
    pick his actions from."""

    name: str  # as in the data, e.g. "Toni Kroos"
    player_id: str
    team: str
    family: str
    tables: dict[str, pd.DataFrame]
    players: players.Players
    profile: pd.DataFrame  # his family's template metrics, one row per player
    places: pd.DataFrame
    matches: pd.DataFrame  # his player_match rows, in date order
    minutes: float

    @property
    def colour(self) -> str:
        return style.accent(self.team)

    @property
    def row(self) -> pd.Series:
        """His line of the players table: family, position, profile, role fits, overall."""
        return self.players.table.loc[self.name]

    def of(self, table: str) -> pd.DataFrame:
        """The rows of a table done by the player."""
        t = self.tables[table]
        return t[t["player_id"] == self.player_id]

    def place(self, key: str) -> tuple[int, int]:
        """His place on a template metric in his family, and among how many players."""
        return int(self.places.loc[self.name, key]), int(self.profile[key].notna().sum())


def build_player(name: str, tables: dict[str, pd.DataFrame] | None = None,
                 profiled: players.Players | None = None) -> PlayerContext:  # fmt: skip
    """The context for the player called `name` (as in the data); `tables` and `profiled`
    can be shared between reports."""
    tables = tables or profile.tables()
    profiled = profiled or players.build()
    row = profiled.table.loc[name]
    pool = profiled.pools[row["family"]]
    played = tables["player_match"]
    played = played[(played["player_id"] == row["player_id"]) & (played["minutes"] > 0)]
    dates = tables["team_match"].drop_duplicates("game_id").set_index("game_id")["match_date"]
    played = played.assign(match_date=played["game_id"].map(dates)).sort_values("match_date")
    return PlayerContext(
        name=name,
        player_id=row["player_id"],
        team=row["team"],
        family=row["family"],
        tables=tables,
        players=profiled,
        profile=pool,
        places=engine.places(pool, templates.measures(row["family"])),
        matches=played,
        minutes=float(row["minutes"]),
    )
