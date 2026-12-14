"""Everything a report's pages share, built once per subject.

`Subject` is what the shared charts (charts.py) rely on, whatever the report is about: a
name (its row in the pool's table), the team it plays for (page header and colour), the
pool's table and its places, and the matches and minutes it covers (page footer). The team
`Context` is one; the player context of the scouting reports will be another.
"""

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from pitchline.reports import data, engine, profile, style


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
    profile: pd.DataFrame  # 24 teams x 53 measures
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
