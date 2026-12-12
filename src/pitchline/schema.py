"""Canonical event schema: the contract every provider adapter's output must pass."""

import pandas as pd
import pandera.pandas as pa
from kloppy.domain import BodyPart, EventType, SetPieceType
from pandera.typing import Series

# Vocabularies are kloppy's enums, lowercased, so any kloppy-supported source maps directly.
EVENT_TYPES = tuple(e.name.lower() for e in EventType)
BODY_PARTS = tuple(e.name.lower() for e in BodyPart)
SET_PIECE_TYPES = tuple(e.name.lower() for e in SetPieceType)
OUTCOMES = ("success", "fail")
POSITION_GROUPS = ("Goalkeeper", "Defender", "Midfielder", "Attacker")

# Coordinate frame: a standard 105 x 68 m pitch (FIFA's recommended size, also used by SPADL).
# Providers each use their own system (StatsBomb 120 x 80, Wyscout/Opta 0-100, kloppy 0-1),
# so every adapter must rescale to this frame and orient it so the team performing each event
# attacks left to right (as in SPADL and StatsBomb), even for defensive actions.
# Origin (0, 0) is a corner; x runs along the length, y across the width.
# Values are standardized metres: real pitch sizes vary and providers don't record them.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


class EventSchema(pa.DataFrameModel):
    """One row per on-ball or off-ball event, from any provider."""

    # Identity: provider IDs kept as strings; `source` says which provider they belong to.
    source: Series[str]
    match_id: Series[str]
    event_id: Series[str]

    # Time: periods 1-2 normal time, 3-4 extra time, 5 penalty shootout.
    period: Series[int] = pa.Field(ge=1, le=5)
    timestamp_s: Series[float] = pa.Field(ge=0)  # seconds from the start of the period

    # Who and what: player is null for team-level events (e.g. formation change).
    team_id: Series[str]
    player_id: Series[str] = pa.Field(nullable=True)
    event_type: Series[str] = pa.Field(isin=EVENT_TYPES)
    outcome: Series[str] = pa.Field(isin=OUTCOMES, nullable=True)  # null when not applicable

    # Possession: the provider's sequence number of the spell of play this event belongs to
    # (1, 2, ... within a match) and the team in control during it, which can differ from
    # team_id (e.g. a defender's tackle). Null when the provider doesn't record possessions.
    possession_id: Series[pd.Int64Dtype] = pa.Field(ge=1, nullable=True)
    possession_team_id: Series[str] = pa.Field(nullable=True)

    # Where, in the pitch frame above: null when the provider has no location (e.g. substitution);
    # end_x/end_y only for events that move the ball (pass, carry, shot).
    x: Series[float] = pa.Field(ge=0, le=PITCH_LENGTH, nullable=True)
    y: Series[float] = pa.Field(ge=0, le=PITCH_WIDTH, nullable=True)
    end_x: Series[float] = pa.Field(ge=0, le=PITCH_LENGTH, nullable=True)
    end_y: Series[float] = pa.Field(ge=0, le=PITCH_WIDTH, nullable=True)

    # Details: null when the provider doesn't record them or they don't apply.
    body_part: Series[str] = pa.Field(isin=BODY_PARTS, nullable=True)
    set_piece_type: Series[str] = pa.Field(isin=SET_PIECE_TYPES, nullable=True)
    xg: Series[float] = pa.Field(ge=0, le=1, nullable=True)  # provider xG, shots only
    extra: Series[str] = pa.Field(nullable=True)  # JSON object of provider-only fields

    class Config:
        strict = True  # reject columns not defined above
        coerce = True  # convert to the declared types (e.g. int IDs to str); fail if impossible
        unique = ["source", "match_id", "event_id"]  # one row per event


class LineupSchema(pa.DataFrameModel):
    """One row per player who played in a match, from any provider."""

    source: Series[str]
    match_id: Series[str]
    team_id: Series[str]
    team_name: Series[str]
    player_id: Series[str]
    player_name: Series[str]  # full name
    player_nickname: Series[str] = pa.Field(nullable=True)  # the provider's short name, if any
    jersey_number: Series[pd.Int64Dtype] = pa.Field(ge=0, nullable=True)
    starter: Series[bool]
    position: Series[str]  # where the player started in this match, e.g. "Right Center Back"
    position_group: Series[str] = pa.Field(isin=POSITION_GROUPS)  # e.g. to leave out keepers
    # time on the pitch up to the end of extra time, stoppage time included; the penalty
    # shootout (period 5) isn't counted, as it isn't play
    minutes: Series[float] = pa.Field(ge=0)
    # when the player came on and went off, on the same clock as events: period and seconds
    # from its start; a stint that runs into the shootout ends at the end of extra time
    start_period: Series[int] = pa.Field(ge=1, le=4)
    start_seconds: Series[float] = pa.Field(ge=0)
    end_period: Series[int] = pa.Field(ge=1, le=4)
    end_seconds: Series[float] = pa.Field(ge=0)

    class Config:
        strict = True
        coerce = True
        unique = ["source", "match_id", "player_id"]


class MatchSchema(pa.DataFrameModel):
    """One row per match, from any provider: when, which stage, who was at home, and how each
    side lined up."""

    source: Series[str]
    match_id: Series[str]
    match_date: Series[pd.Timestamp]
    stage: Series[str]  # e.g. "Group Stage", "Round of 16", "Final"
    home_team_id: Series[str]
    away_team_id: Series[str]
    home_formation: Series[str]  # at kick-off, e.g. "4-2-3-1"; changes are formation_change events
    away_formation: Series[str]

    class Config:
        strict = True
        coerce = True
        unique = ["source", "match_id"]


class FreezeFrameSchema(pa.DataFrameModel):
    """One row per player visible in an event's freeze frame (e.g. StatsBomb 360): a snapshot of
    where the players the camera saw stood at that moment. Off-ball players have no identity:
    only their side and role. Coordinates are in the event's frame: the acting team attacks
    left to right."""

    source: Series[str]
    match_id: Series[str]
    event_id: Series[str]  # the event the frame belongs to
    player_index: Series[int] = pa.Field(ge=0)  # order within the frame
    teammate: Series[bool]  # on the acting team's side
    actor: Series[bool]  # the player on the ball (the event's player)
    keeper: Series[bool]
    x: Series[float]
    y: Series[float]

    class Config:
        strict = True
        coerce = True
        unique = ["source", "match_id", "event_id", "player_index"]
