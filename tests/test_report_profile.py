"""The team profile: 54 catalogue measures for the 24 teams, and their places."""

import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import data, engine, profile


def test_carries_into_a_zone_must_start_outside_it():
    acts = pd.DataFrame(
        {"team_id": "a", "type_name": ["dribble", "dribble", "dribble", "pass"],
         "start_x": [60.0, 75.0, 60.0, 60.0], "start_y": 34.0,
         "end_x": [75.0, 80.0, 65.0, 75.0], "end_y": 34.0}
    )  # fmt: skip
    entries = profile.carries_into(acts, lambda x, y: x >= profile.FINAL_THIRD)
    assert entries.to_dict() == {"a": 1}  # not the one already inside, nor the pass


def test_ball_losses_are_failed_actions_and_being_tackled():
    acts = pd.DataFrame(
        {"team_id": "a", "start_x": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "start_y": 34.0,
         "type_name": ["pass", "pass", "take_on", "bad_touch", "bad_touch", "goalkick"],
         "result_name": ["fail", "success", "fail", "fail", "owngoal", "fail"]}
    )  # fmt: skip
    extra = pd.DataFrame({"team_id": "a", "event_type": ["dispossessed", "pressure"],
                          "x": [70.0, 80.0], "y": 34.0})  # fmt: skip
    losses = profile.ball_losses(acts, extra)
    assert sorted(losses["x"]) == [10.0, 30.0, 40.0, 70.0]  # no own goal, no set piece


def test_directness_is_metres_advanced_per_second_on_the_ball():
    acts = pd.DataFrame(
        {"game_id": "g", "team_id": "a", "possession_team_id": ["a", "a", "b", "a", "a"],
         "possession_id": [1, 1, 1, 2, 3], "action_id": [1, 2, 3, 4, 5],
         "start_x": [20.0, 30.0, 50.0, 40.0, 60.0], "end_x": [30.0, 50.0, 40.0, 45.0, 70.0]}
    )  # fmt: skip
    poss = pd.DataFrame({"game_id": "g", "team_id": "a", "possession_id": [1, 2, 3],
                         "duration": [6.0, 3.0, 0.0]})  # fmt: skip
    # possession 1: from x = 20 to 50 in 6 s (the other team's touch left out); 2 has one
    # action and 3 no duration: neither counts
    assert profile.directness(acts, poss).to_dict() == {"a": pytest.approx(30 / 6)}


def test_places_follow_the_direction_and_percentiles_stay_inside():
    table = pd.DataFrame({m.key: [1.0, 2.0, 3.0] for m in profile.MEASURES},
                         index=["x", "y", "z"])  # fmt: skip
    places = engine.places(table, profile.MEASURES)
    assert places.loc["x", "ppda"] == 1  # lower is better
    assert places.loc["z", "npxg"] == 1  # higher is better
    assert places.loc["z", "possession_share"] == 1  # style: ranked from the highest
    pct = engine.percentiles(table)
    assert pct["npxg"].tolist() == pytest.approx([1 / 6, 1 / 2, 5 / 6])


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def table():
    return profile.profile()


def test_every_team_and_every_measure(table):
    keys = [m.key for m in profile.MEASURES]
    assert len(keys) == len(set(keys)) == 54
    assert list(table.columns) == keys
    assert set(table.index) == set(data.teams())
    assert set(m.group for m in profile.MEASURES) == set(profile.PHASES)
    # only these can be undefined: a team that met one kind of line, or was rarely behind
    assert set(table.columns[table.isna().any()]) <= {"high_press_completion_gap",
                                                      "chasing_npxg_gain"}  # fmt: skip


def test_measures_read_from_team_match_are_its_averages(table):
    means = data.gold("team_match").groupby("team_name").mean(numeric_only=True)
    for key in ("possession_share", "ppda", "npxg", "xg_against", "defensive_line_height",
                "high_turnovers", "field_tilt"):  # fmt: skip
        assert table[key].to_numpy() == pytest.approx(means.loc[table.index, key].to_numpy())


def test_shares_are_between_zero_and_one(table):
    for m in profile.MEASURES:
        if m.fmt.endswith("%}") and "+" not in m.fmt:
            assert table[m.key].dropna().between(0, 1).all(), m.key


def test_finishing_is_goals_minus_xg_and_matches_the_scores(table):
    shots = data.gold("shots")
    shots = shots[(shots["period_id"] < 5) & (shots["shot_type"] != "penalty")]
    by = shots.groupby("team_name")
    assert table["finishing"].to_numpy() == pytest.approx(
        (by["is_goal"].sum() - by["xg"].sum())[table.index].to_numpy()
    )
