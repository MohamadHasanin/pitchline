"""Convert raw StatsBomb files into canonical silver tables: events (EventSchema), lineups
(LineupSchema) and 360 freeze frames (FreezeFrameSchema), one Parquet file per match each, and
the matches (MatchSchema) in one file."""

import json
from pathlib import Path

import pandas as pd
from kloppy import statsbomb
from kloppy.domain import (
    BodyPartQualifier,
    CardType,
    Dimension,
    DuelQualifier,
    DuelType,
    Event,
    EventDataset,
    EventType,
    ExpectedGoals,
    GoalkeeperQualifier,
    MetricPitchDimensions,
    Orientation,
    PassQualifier,
    PassType,
    Point,
    PositionType,
    SetPieceQualifier,
    StatsBombCoordinateSystem,
)
from kloppy.infra.serializers.event.statsbomb.helpers import parse_coordinates

from pitchline.ingest.statsbomb import MATCHES, RAW_DIR
from pitchline.schema import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    EventSchema,
    FreezeFrameSchema,
    LineupSchema,
    MatchSchema,
)

SOURCE = "statsbomb"
SILVER_DIR = Path("data/silver/events") / SOURCE
LINEUPS_DIR = Path("data/silver/lineups") / SOURCE
FRAMES_DIR = Path("data/silver/freeze_frames") / SOURCE
MATCHES_FILE = Path("data/silver/matches") / f"{SOURCE}.parquet"
SHOOTOUT = 5  # period id of the penalty shootout
SENT_OFF = (CardType.SECOND_YELLOW, CardType.RED)

# The canonical pitch frame from schema.py, in the form kloppy's transform() expects.
PITCH = MetricPitchDimensions(
    x_dim=Dimension(0, PITCH_LENGTH),
    y_dim=Dimension(0, PITCH_WIDTH),
    pitch_length=PITCH_LENGTH,
    pitch_width=PITCH_WIDTH,
    standardized=True,
)

# kloppy results (PassResult, ShotResult, DuelResult, ...) that count as a success;
# every other result is a fail, and events without a result get no outcome.
SUCCESS_RESULTS = {"COMPLETE", "GOAL", "WON", "SUCCESS"}

# Provider locations can sit just off the pitch (e.g. a corner recorded at x=120.1 of 120).
# Values within this many metres of an edge are moved onto it; anything further is left
# unchanged so EventSchema rejects it as a real error.
EDGE_TOLERANCE = 1.0

# StatsBomb's own 120 x 80 yard pitch, for converting 360 points the way kloppy converts events
STATSBOMB_PITCH = StatsBombCoordinateSystem().pitch_dimensions


def load_match(match_id: int) -> EventDataset:
    """Read one match's raw events and lineups with kloppy, in the canonical pitch frame."""
    dataset = statsbomb.load(
        event_data=RAW_DIR / f"events/{match_id}.json",
        lineup_data=RAW_DIR / f"lineups/{match_id}.json",
    )
    return dataset.transform(
        to_pitch_dimensions=PITCH, to_orientation=Orientation.ACTION_EXECUTING_TEAM
    )


def outcome(event: Event) -> str | None:
    if event.result is None:
        return None
    return "success" if event.result.name in SUCCESS_RESULTS else "fail"


def qualifier(event: Event, kind: type) -> str | None:
    """Value of the event's first qualifier of `kind` (e.g. BodyPartQualifier), lowercased."""
    for q in event.qualifiers or []:
        if isinstance(q, kind):
            return q.value.name.lower()
    return None


def on_pitch(value: float, upper: float) -> float:
    """Move `value` onto the [0, upper] range if it's within EDGE_TOLERANCE of an edge."""
    if -EDGE_TOLERANCE <= value < 0:
        return 0.0
    if upper < value <= upper + EDGE_TOLERANCE:
        return upper
    return value


def end_point(event: Event) -> Point | None:
    """Where the ball ended up; kloppy names it differently per event type."""
    for attr in ("receiver_coordinates", "end_coordinates", "result_coordinates"):
        if point := getattr(event, attr, None):
            return point
    return None


def xg(event: Event) -> float | None:
    """Provider xG, shots only: kloppy copies it onto duels it derives from a shot."""
    if event.event_type != EventType.SHOT:
        return None
    return next((s.value for s in event.statistics or [] if isinstance(s, ExpectedGoals)), None)


def extra(event: Event, event_id: str) -> str:
    """StatsBomb-only fields as JSON; derived events (ids like "out-<id>", "card-<id>") carry
    their source event's raw data, so they don't repeat its type."""
    raw = event.raw_event
    # how the phase of play started, e.g. from_corner, from_throw_in, regular_play
    fields = {"play_pattern": raw["play_pattern"]["name"].lower().replace(" ", "_")}
    if event_id == raw["id"]:
        fields["type"] = raw["type"]["name"]
        if raw.get("under_pressure"):
            fields["under_pressure"] = True
        if raw.get("counterpress"):  # within 5 s of the team losing the ball
            fields["counterpress"] = True
        # StatsBomb's assists: the pass right before a goal ("goal") or another shot ("shot"),
        # and on each shot the id of the pass that set it up (none for e.g. penalties)
        passed = raw.get("pass") or {}
        if passed.get("goal_assist"):
            fields["assist"] = "goal"
        elif passed.get("shot_assist"):
            fields["assist"] = "shot"
        if (passed.get("outcome") or {}).get("name") == "Pass Offside":  # who was caught
            fields["offside_player_id"] = str(passed["recipient"]["id"])
        if key_pass := (raw.get("shot") or {}).get("key_pass_id"):
            fields["key_pass_id"] = key_pass
    if event.result is not None:
        fields["result"] = event.result.name.lower()
    if card := getattr(event, "card_type", None):  # only on card events
        fields["card"] = card.name.lower()  # first_yellow, second_yellow or red
    # SPADL tells crosses and goalkeeper actions apart; a pass can have several pass qualifiers.
    if PassQualifier(PassType.CROSS) in (event.qualifiers or []):
        fields["pass_type"] = "cross"
    if PassQualifier(PassType.HIGH_PASS) in (event.qualifiers or []):
        fields["pass_height"] = "high"  # decides crossed vs short corners and free kicks
    if keeper := qualifier(event, GoalkeeperQualifier):
        fields["keeper"] = keeper  # save, claim, punch, pick_up, ...
    if formation := getattr(event, "formation_type", None):  # only on formation changes
        fields["formation"] = formation.value  # the new one, e.g. "4-1-2-1-2"
    # A duel can carry several kinds (e.g. a 50/50 is ground + loose ball); keep the first in
    # this order, since SPADL only counts ground duels that aren't 50/50s (as tackles).
    kinds = {q.value for q in event.qualifiers or [] if isinstance(q, DuelQualifier)}
    order = (DuelType.AERIAL, DuelType.LOOSE_BALL, DuelType.GROUND)
    if kind := next((k for k in order if k in kinds), None):
        fields["duel"] = kind.name.lower()  # aerial, ground or loose_ball
    return json.dumps(fields)


def to_canonical(dataset: EventDataset, match_id: int) -> pd.DataFrame:
    """One row per kloppy event, with exactly the EventSchema columns."""
    rows, seen = [], set()
    for e in dataset.events:
        # kloppy splits a foul with a card into two events sharing one id; prefix the second
        # with its type ("card-<id>"), like kloppy's own derived events ("out-<id>").
        event_id = e.event_id
        if event_id in seen:
            event_id = f"{e.event_type.name.lower()}-{event_id}"
        seen.add(event_id)

        start, end = e.coordinates, end_point(e)
        rows.append(
            {
                "source": SOURCE,
                "match_id": str(match_id),
                "event_id": event_id,
                "period": e.period.id,
                "timestamp_s": e.timestamp.total_seconds(),
                "team_id": e.team.team_id,
                "player_id": e.player.player_id if e.player else None,
                "event_type": e.event_type.name.lower(),
                "outcome": outcome(e),
                # derived events carry their source event's raw data, so the same possession
                "possession_id": e.raw_event["possession"],
                "possession_team_id": str(e.raw_event["possession_team"]["id"]),
                "x": on_pitch(start.x, PITCH_LENGTH) if start else None,
                "y": on_pitch(start.y, PITCH_WIDTH) if start else None,
                "end_x": on_pitch(end.x, PITCH_LENGTH) if end else None,
                "end_y": on_pitch(end.y, PITCH_WIDTH) if end else None,
                "body_part": qualifier(e, BodyPartQualifier),
                "set_piece_type": qualifier(e, SetPieceQualifier),
                "xg": xg(e),
                "extra": extra(e, event_id),
            }
        )
    return pd.DataFrame(rows)


def position_group(position: PositionType) -> str:
    """Goalkeeper, Defender, Midfielder or Attacker. kloppy 3.19 raises KeyError for wing backs
    (their parent "WingBack" is missing from PositionType); they are defenders."""
    try:
        return position.position_group.name
    except KeyError:
        return "Defender"


def period_length(period) -> float:
    """Seconds played in a period, stoppage time included."""
    return (period.end_timestamp - period.start_timestamp).total_seconds()


def sendings_off(dataset: EventDataset) -> dict[str, tuple[int, float]]:
    """When each sent-off player (second yellow or red) left the pitch: (period, seconds)."""
    off = {}
    for e in dataset.events:
        if e.event_type == EventType.CARD and e.player and e.card_type in SENT_OFF:
            off.setdefault(e.player.player_id, (e.period.id, e.timestamp.total_seconds()))
    return off


def to_lineups(dataset: EventDataset, match_id: int) -> pd.DataFrame:
    """One row per player who played: the position they started in, when they came on and went
    off, and the minutes in between (stoppage time included), with StatsBomb's nickname from
    the raw file. A stint ends at the end of extra time (the shootout isn't play), or when the
    player was sent off: StatsBomb's lineups list a sent-off player on until the final whistle."""
    raw = json.loads((RAW_DIR / f"lineups/{match_id}.json").read_bytes())
    nicknames = {str(p["player_id"]): p["player_nickname"] for t in raw for p in t["lineup"]}
    periods = {p.id: p for p in dataset.metadata.periods}
    sent_off = sendings_off(dataset)
    rows = []
    for played in dataset.aggregate("minutes_played"):
        player = played.player
        start = next(v for v in player.positions.items.values() if v is not None)  # first role
        on = (played.start_time.period.id, played.start_time.timestamp.total_seconds())
        off = (played.end_time.period.id, played.end_time.timestamp.total_seconds())
        if off[0] == SHOOTOUT:
            off = (SHOOTOUT - 1, period_length(periods[SHOOTOUT - 1]))
        if player.player_id in sent_off:
            off = min(off, sent_off[player.player_id])
        seconds = sum(  # on to off, period by period
            (off[1] if p == off[0] else period_length(periods[p])) - (on[1] if p == on[0] else 0)
            for p in range(on[0], off[0] + 1)
        )
        rows.append(
            {
                "source": SOURCE,
                "match_id": str(match_id),
                "team_id": player.team.team_id,
                "team_name": player.team.name,
                "player_id": player.player_id,
                "player_name": player.name,
                "player_nickname": nicknames.get(player.player_id),
                "jersey_number": player.jersey_no,
                "starter": player.starting,
                "position": start.long_name,
                "position_group": position_group(start),
                "minutes": seconds / 60,
                "start_period": on[0],
                "start_seconds": on[1],
                "end_period": off[0],
                "end_seconds": off[1],
            }
        )
    return pd.DataFrame(rows)


def starting_formations(dataset: EventDataset) -> dict[str, str]:
    """Each team's formation at kick-off, e.g. "4-2-3-1", by team id."""
    return {t.team_id: t.starting_formation.value for t in dataset.metadata.teams}


def to_matches(matches: list[dict], formations: dict[str, dict[str, str]]) -> pd.DataFrame:
    """One row per match of the raw match list, with each side's starting formation
    (`formations`: match id -> team id -> formation)."""
    rows = []
    for m in matches:
        home, away = str(m["home_team"]["home_team_id"]), str(m["away_team"]["away_team_id"])
        started = formations[str(m["match_id"])]
        rows.append(
            {
                "source": SOURCE,
                "match_id": str(m["match_id"]),
                "match_date": m["match_date"],
                "stage": m["competition_stage"]["name"],
                "home_team_id": home,
                "away_team_id": away,
                "home_formation": started[home],
                "away_formation": started[away],
            }
        )
    return pd.DataFrame(rows)


def xy_fidelity(raw_events: list[dict]) -> int:
    """StatsBomb's location precision, as kloppy decides it: 2 (0.1-yard cells) if any non-shot
    location has decimals, else 1 (1-yard cells)."""
    for e in raw_events:
        if "location" in e and e["type"]["name"] != "Shot":
            x, y = e["location"][:2]
            if not (x.is_integer() and y.is_integer()):
                return 2
    return 1


def to_freeze_frames(match_id: int) -> pd.DataFrame:
    """One row per player in each event's 360 freeze frame, read from the raw file. kloppy would
    swap a shot's 360 frame for the event data's own shot frame (other players, with names), so
    the raw points are converted here exactly as kloppy converts event locations: the
    half-cell offset, then StatsBomb's pitch to the canonical one. Frames, like event
    locations, are already in the acting team's direction."""
    raw_events = json.loads((RAW_DIR / f"events/{match_id}.json").read_bytes())
    fidelity = xy_fidelity(raw_events)
    frames = json.loads((RAW_DIR / f"three-sixty/{match_id}.json").read_bytes())
    rows = []
    for frame in frames:
        for i, player in enumerate(frame["freeze_frame"]):
            cell = parse_coordinates(player["location"], fidelity)
            point = PITCH.from_metric_base(STATSBOMB_PITCH.to_metric_base(cell))
            rows.append(
                {
                    "source": SOURCE,
                    "match_id": str(match_id),
                    "event_id": frame["event_uuid"],
                    "player_index": i,
                    "teammate": player["teammate"],
                    "actor": player["actor"],
                    "keeper": player["keeper"],
                    "x": point.x,
                    "y": point.y,
                }
            )
    return pd.DataFrame(rows)


def save(table: pd.DataFrame, path: Path) -> Path:
    """Write a table as Parquet; atomic, so a crash never leaves a partial file at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def write_match(match_id: int) -> tuple[list[Path], dict[str, str]]:
    """Convert one match, validate its events, lineups and freeze frames, and write them;
    returns the paths and the teams' starting formations, which go in the matches table."""
    dataset = load_match(match_id)
    events = EventSchema.validate(to_canonical(dataset, match_id))
    lineups = LineupSchema.validate(to_lineups(dataset, match_id))
    frames = FreezeFrameSchema.validate(to_freeze_frames(match_id))
    paths = [
        save(events, SILVER_DIR / f"{match_id}.parquet"),
        save(lineups, LINEUPS_DIR / f"{match_id}.parquet"),
        save(frames, FRAMES_DIR / f"{match_id}.parquet"),
    ]
    return paths, starting_formations(dataset)


def adapt() -> None:
    """Rebuild silver events and lineups for every match in the raw match list, and the matches."""
    matches = json.loads((RAW_DIR / MATCHES).read_bytes())
    formations = {}
    for i, m in enumerate(matches, start=1):
        paths, formations[str(m["match_id"])] = write_match(m["match_id"])
        print(f"[{i}/{len(matches)}]", *paths)
    print(save(MatchSchema.validate(to_matches(matches, formations)), MATCHES_FILE))


if __name__ == "__main__":
    adapt()
