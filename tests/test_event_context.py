"""event_context on small hand-built freeze frames, so each geometric rule is checked."""

import pandas as pd
import pytest

from pitchline.metrics.event_context import event_context


def one_event(x, y, players, end=(None, None)):
    """(events, frames) for one event at (x, y): `players` are (teammate, keeper, x, y), and the
    actor is added at the event's location."""
    events = pd.DataFrame(
        {"match_id": "g", "event_id": "e", "x": [x], "y": [y], "end_x": [end[0]], "end_y": [end[1]]}
    )
    rows = [(True, True, False, x, y), *((t, False, k, px, py) for t, k, px, py in players)]
    frames = pd.DataFrame(
        {
            "match_id": "g",
            "event_id": "e",
            "player_index": range(len(rows)),
            "teammate": [r[0] for r in rows],
            "actor": [r[1] for r in rows],
            "keeper": [r[2] for r in rows],
            "x": [float(r[3]) for r in rows],
            "y": [float(r[4]) for r in rows],
        }
    )
    return events, frames


def test_counts_and_nearest_opponent():
    events, frames = one_event(50, 34, [(True, False, 40, 30), (False, False, 53, 38)])
    row = event_context(events, frames).iloc[0]
    assert (row["teammates_visible"], row["opponents_visible"]) == (1, 1)
    assert row["nearest_opponent"] == pytest.approx(5.0)  # a 3-4-5 triangle


def test_opponents_goal_side_leave_out_the_keeper_and_those_behind_the_ball():
    players = [(False, False, 70, 34), (False, False, 30, 34), (False, True, 103, 34)]
    row = event_context(*one_event(50, 34, players)).iloc[0]
    assert row["opponents_goal_side"] == 1


def test_a_pass_bypasses_the_opponents_it_goes_past():
    players = [(False, False, 60, 34), (False, False, 70, 20), (False, False, 95, 34)]
    row = event_context(*one_event(50, 34, players, end=(80, 34))).iloc[0]
    assert row["opponents_bypassed"] == 2  # not the one still between the ball and the goal
    assert pd.isna(event_context(*one_event(50, 34, players)).iloc[0]["opponents_bypassed"])


def test_opponents_in_the_shot_cone_include_the_keeper():
    players = [(False, True, 104, 34), (False, False, 95, 34), (False, False, 95, 10)]
    row = event_context(*one_event(88, 34, players)).iloc[0]
    assert row["opponents_in_cone"] == 2  # keeper and the blocker, not the one out wide
    assert (row["keeper_x"], row["keeper_y"]) == (104, 34)


def test_defensive_line_is_the_mean_of_the_four_deepest_outfield_opponents():
    xs = [60, 80, 84, 86, 90, 70]
    players = [(False, False, x, 10 + 8 * i) for i, x in enumerate(xs)] + [(False, True, 103, 34)]
    row = event_context(*one_event(50, 34, players)).iloc[0]
    assert row["defensive_line_x"] == pytest.approx((80 + 84 + 86 + 90) / 4)
    few = event_context(*one_event(50, 34, players[:3])).iloc[0]  # under four visible
    assert pd.isna(few["defensive_line_x"])


def test_frames_whose_actor_is_elsewhere_are_left_out():
    events, frames = one_event(50, 34, [(False, False, 53, 38)])
    frames.loc[frames["actor"], ["x", "y"]] = [20.0, 10.0]  # a shared frame from the other side
    assert event_context(events, frames).empty
