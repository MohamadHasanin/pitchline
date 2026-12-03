"""Gold events that aren't SPADL actions: pressures, recoveries, fouls won, dispossessions,
aerial duels and offsides. SPADL keeps only actions that move the ball, and its order drives
VAEP, xT and the possession rules, so these stay in their own table, next to it.

Locations are in the player's team frame (attacking left to right), as for actions.
"""

import json

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from pitchline.metrics.spadl import fill_possessions
from pitchline.schema import PITCH_LENGTH, PITCH_WIDTH

EXTRA_TYPES = ("pressure", "recovery", "foul_won", "dispossessed", "aerial_duel", "offside")


class EventsExtraSchema(pa.DataFrameModel):
    """One row per extra event."""

    game_id: Series[str]
    event_id: Series[str]  # the silver event (for an offside pass, the pass)
    period_id: Series[int] = pa.Field(ge=1, le=5)
    time_seconds: Series[float] = pa.Field(ge=0)  # from the start of the period
    team_id: Series[str]
    player_id: Series[str]  # for an offside, the player caught
    event_type: Series[str] = pa.Field(isin=EXTRA_TYPES)
    won: Series[pd.BooleanDtype] = pa.Field(nullable=True)  # aerial duels only
    counterpress: Series[bool]  # within 5 s of the team losing the ball
    x: Series[float] = pa.Field(ge=0, le=PITCH_LENGTH)
    y: Series[float] = pa.Field(ge=0, le=PITCH_WIDTH)
    possession_id: Series[int] = pa.Field(ge=1)
    possession_team_id: Series[str]

    class Config:
        strict = True
        coerce = True
        unique = ["game_id", "event_id"]


def extra_events(events: pd.DataFrame) -> pd.DataFrame:
    """The extra events of the matches in `events` (silver), validated by EventsExtraSchema."""
    events = pd.concat(fill_possessions(match) for _, match in events.groupby("match_id"))
    extra = events["extra"].map(json.loads)
    provider_type = extra.map(lambda d: d.get("type"))
    kinds = {
        "pressure": events["event_type"] == "pressure",
        "recovery": events["event_type"] == "recovery",
        "foul_won": provider_type == "Foul Won",
        "dispossessed": provider_type == "Dispossessed",
        "aerial_duel": extra.map(lambda d: d.get("duel")) == "aerial",
        "offside": provider_type == "Offside",
    }
    rows = [events[mask].assign(kind=kind) for kind, mask in kinds.items()]
    # offside passes: the player caught is the pass's receiver, standing where it ended
    offside = extra.map(lambda d: d.get("offside_player_id"))
    passes = events[offside.notna()]
    rows.append(
        passes.assign(
            kind="offside", player_id=offside[passes.index], x=passes["end_x"], y=passes["end_y"]
        )
    )
    table = pd.concat(rows)
    table_extra = table["extra"].map(json.loads)
    table = pd.DataFrame(
        {
            "game_id": table["match_id"],
            "event_id": table["event_id"],
            "period_id": table["period"],
            "time_seconds": table["timestamp_s"],
            "team_id": table["team_id"],
            "player_id": table["player_id"],
            "event_type": table["kind"],
            "won": table["outcome"]
            .map({"success": True, "fail": False})
            .where(table["kind"] == "aerial_duel"),
            "counterpress": table_extra.map(lambda d: d.get("counterpress", False)),
            "x": table["x"],
            "y": table["y"],
            "possession_id": table["possession_id"],
            "possession_team_id": table["possession_team_id"],
        }
    )
    table = table.sort_values(["game_id", "period_id", "time_seconds"], kind="stable")
    return EventsExtraSchema.validate(table.reset_index(drop=True))
