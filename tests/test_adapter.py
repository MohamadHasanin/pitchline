import json

import numpy as np
import pandas as pd
import pytest

from pitchline.adapters.statsbomb import (
    FRAMES_DIR,
    LINEUPS_DIR,
    MATCHES_FILE,
    SILVER_DIR,
    SOURCE,
)
from pitchline.ingest.statsbomb import RAW_DIR
from pitchline.schema import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    EventSchema,
    FreezeFrameSchema,
    LineupSchema,
    MatchSchema,
)

OFF_PITCH = 10.0  # metres: StatsBomb estimates players just outside the camera's view

pytestmark = pytest.mark.skipif(
    not SILVER_DIR.exists(), reason="no silver data, run `make silver` first"
)


def test_one_file_per_match(matches):
    assert {int(p.stem) for p in SILVER_DIR.glob("*.parquet")} == {m["match_id"] for m in matches}


def test_match_passes_schema(match):
    events = EventSchema.validate(pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet"))
    assert (events["source"] == SOURCE).all()
    assert (events["match_id"] == str(match["match_id"])).all()


def test_lineups_pass_schema_with_eleven_starters_and_one_keeper(match):
    lineups = LineupSchema.validate(pd.read_parquet(LINEUPS_DIR / f"{match['match_id']}.parquet"))
    starters = lineups[lineups["starter"]]
    assert lineups["team_id"].nunique() == 2
    assert (starters.groupby("team_id").size() == 11).all()
    assert (
        starters.groupby("team_id")["position_group"].agg(lambda g: (g == "Goalkeeper").sum()) == 1
    ).all()


def test_lineup_times_on_the_pitch_add_up_to_minutes(match):
    """Starters come on at kick-off, and on to off (period by period) equals `minutes`."""
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    lineups = pd.read_parquet(LINEUPS_DIR / f"{match['match_id']}.parquet")
    length = events[events["period"] < 5].groupby("period")["timestamp_s"].max()  # period ends
    starters = lineups[lineups["starter"]]
    assert ((starters["start_period"] == 1) & (starters["start_seconds"] == 0)).all()
    for p in lineups.itertuples():
        played = sum(
            (p.end_seconds if period == p.end_period else length[period])
            - (p.start_seconds if period == p.start_period else 0)
            for period in range(p.start_period, p.end_period + 1)
        )
        assert played / 60 == pytest.approx(p.minutes, abs=1e-3)


def test_lineups_hold_every_player_with_actions(match):
    """Only players booked on the bench (a card and nothing else) may be missing."""
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    lineups = pd.read_parquet(LINEUPS_DIR / f"{match['match_id']}.parquet")
    missing = events[events["player_id"].notna() & ~events["player_id"].isin(lineups["player_id"])]
    assert (missing["event_type"] == "card").all()


def test_matches_pass_schema_and_follow_the_match_list(matches):
    table = MatchSchema.validate(pd.read_parquet(MATCHES_FILE)).set_index("match_id")
    assert set(table.index) == {str(m["match_id"]) for m in matches}
    for m in matches:
        row = table.loc[str(m["match_id"])]
        assert row["home_team_id"] == str(m["home_team"]["home_team_id"])
        assert row["away_team_id"] == str(m["away_team"]["away_team_id"])
    formations = pd.concat([table["home_formation"], table["away_formation"]])
    assert formations.str.fullmatch(r"\d(-\d)+").all()  # e.g. 4-2-3-1


def test_formation_changes_record_the_new_formation(match):
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    changes = events.loc[events["event_type"] == "formation_change", "extra"]
    formations = changes.map(lambda s: json.loads(s).get("formation"))
    assert formations.str.fullmatch(r"\d(-\d)+").all()


def test_assist_flags_and_key_pass_links(match):
    """Assist flags sit on passes; every shot's key pass is a flagged pass by the same team,
    flagged 'goal' exactly when the shot is a goal."""
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    extra = events["extra"].map(json.loads)
    assist = extra.map(lambda d: d.get("assist"))
    assert set(events.loc[assist.notna(), "event_type"]) <= {"pass"}
    shots = events[extra.map(lambda d: "key_pass_id" in d)]
    passes = events.set_index("event_id")
    for _, shot in shots.iterrows():
        key = passes.loc[json.loads(shot["extra"])["key_pass_id"]]
        assert key["team_id"] == shot["team_id"]
        flag = json.loads(key["extra"])["assist"]
        assert (flag == "goal") == (json.loads(shot["extra"]).get("result") == "goal")


def test_sent_off_players_leave_the_pitch_at_their_card(match):
    """StatsBomb lists a sent-off player on until the final whistle; silver ends his stint."""
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    lineups = pd.read_parquet(LINEUPS_DIR / f"{match['match_id']}.parquet").set_index("player_id")
    card = events["extra"].map(lambda s: json.loads(s).get("card"))
    sent_off = events[card.isin(["second_yellow", "red"]) & events["player_id"].isin(lineups.index)]
    for _, c in sent_off.iterrows():
        row = lineups.loc[c["player_id"]]
        assert (row["end_period"], row["end_seconds"]) == (
            c["period"],
            pytest.approx(c["timestamp_s"]),
        )


def test_freeze_frames_pass_schema_with_one_actor_each(match):
    frames = pd.read_parquet(FRAMES_DIR / f"{match['match_id']}.parquet")
    FreezeFrameSchema.validate(frames)
    assert (frames.groupby("event_id")["actor"].sum() == 1).all()
    assert frames["x"].between(-OFF_PITCH, PITCH_LENGTH + OFF_PITCH).all()
    assert frames["y"].between(-OFF_PITCH, PITCH_WIDTH + OFF_PITCH).all()


def test_freeze_frames_belong_to_silver_events(match):
    """Except StatsBomb's 'Own Goal For', which silver leaves out: it keeps the own goal once."""
    frames = pd.read_parquet(FRAMES_DIR / f"{match['match_id']}.parquet")
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    missing = set(frames["event_id"]) - set(events["event_id"])
    raw = json.loads((RAW_DIR / f"events/{match['match_id']}.json").read_bytes())
    assert {e["type"]["name"] for e in raw if e["id"] in missing} <= {"Own Goal For"}


def test_passers_stand_where_their_pass_starts(match):
    """Frames share the events' coordinates and direction: the actor of a pass is at its start
    (other events, such as duels, can have a frame from the other player's side)."""
    frames = pd.read_parquet(FRAMES_DIR / f"{match['match_id']}.parquet")
    events = pd.read_parquet(SILVER_DIR / f"{match['match_id']}.parquet")
    passes = events[events["event_type"] == "pass"][["event_id", "x", "y"]]
    actors = frames[frames["actor"]].merge(passes, on="event_id", suffixes=("", "_pass"))
    gap = np.hypot(actors["x"] - actors["x_pass"], actors["y"] - actors["y_pass"])
    assert len(actors) > 0 and (gap <= 2).mean() > 0.99
