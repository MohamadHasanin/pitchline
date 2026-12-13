"""Everything a report's pages share, built once per team: its name and id, the tables
(without the shootout), the 24-team profile and places, its matches and minutes."""

from dataclasses import dataclass

import pandas as pd

from pitchline.reports import data, profile


@dataclass
class Context:
    team: str  # name as in the data, e.g. "Spain"
    team_id: str
    tables: dict[str, pd.DataFrame]
    profile: pd.DataFrame  # 24 teams x 53 measures
    places: pd.DataFrame
    matches: pd.DataFrame  # the team's matches, from its side
    minutes: float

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
        places=profile.places(table),
        matches=matches,
        minutes=data.minutes_played(matches["match_id"]),
    )
