"""player_match.sql run on a tiny hand-built match, so its rules are checked case by case."""

import duckdb
import pandas as pd
import pytest

from pitchline.gold.run import SQL_DIR

# One possession of team "a" (x grows towards the opponent's goal), ending in a 0.3 xG shot:
#   p4 carries, p1 passes, p2 carries then plays the key pass, p3 carries then shoots.
MOVE = [  # player, type, start_x, end_x
    ("p4", "dribble", 30.0, 40.0),
    ("p1", "pass", 40.0, 50.0),
    ("p2", "dribble", 50.0, 60.0),
    ("p2", "pass", 60.0, 90.0),  # key pass: the team's next action is the shot
    ("p3", "dribble", 90.0, 95.0),  # straight into his own shot
    ("p3", "shot", 95.0, 105.0),
]


def run_player_match() -> pd.DataFrame:
    actions = pd.DataFrame(
        {
            "game_id": "g",
            "original_event_id": [f"e{i}" for i in range(len(MOVE))],
            "action_id": range(len(MOVE)),
            "period_id": 1,
            "time_seconds": [float(i) for i in range(len(MOVE))],
            "team_id": "a",
            "player_id": [m[0] for m in MOVE],
            "possession_id": 1,
            "possession_team_id": "a",
            "start_x": [m[2] for m in MOVE],
            "start_y": 34.0,
            "end_x": [m[3] for m in MOVE],
            "end_y": 34.0,
            "type_name": [m[1] for m in MOVE],
            "result_name": ["success"] * 5 + ["fail"],  # the shot is missed
            "xt": 0.0,
            "offensive_value": 0.0,
            "defensive_value": 0.0,
            "vaep_value": 0.0,
        }
    )
    receipt = '{"type": "Ball Receipt*"}'
    events = pd.DataFrame(
        {
            "match_id": "g",
            "event_id": [*actions["original_event_id"], "c1", "r1", "r2", "r3", "r4"],
            "event_type": [
                "carry",
                "pass",
                "carry",
                "pass",
                "carry",
                "shot",
                "card",
                *["generic"] * 4,
            ],
            "period": 1,
            "player_id": [*actions["player_id"], "p1", "p2", "p3", "p2", "p1"],
            "x": [m[2] for m in MOVE] + [None, 50.0, 90.0, 60.0, 20.0],
            "xg": [None] * 5 + [0.3] + [None] * 5,
            "extra": ["{}"] * 6 + ['{"card": "first_yellow"}'] + [receipt] * 4,  # p1 is booked
        }
    )
    # 360: framed events. p4's carry isn't a pass; r3 (p2's second receipt) has no frame.
    event_context = pd.DataFrame(
        {
            "game_id": "g",
            "event_id": ["e0", "e1", "e3", "r1", "r2", "r4"],
            "opponents_bypassed": [5.0, 3.0, 2.0, None, None, None],
            "nearest_opponent": [None, None, None, 2.5, 4.0, 8.0],
            # r1: 30 m in front of the back line, 5 goal side, 2 behind; r2: level with the back
            # line; r4: deep in his own half, with nobody behind him
            "defensive_line_x": [None, None, None, 80.0, 90.0, 60.0],
            "opponents_goal_side": [0, 0, 0, 5, 1, 3],
            "opponents_behind": [0, 0, 0, 2, 6, 0],
        }
    )
    events_extra = pd.DataFrame(  # p4 counter-presses and is fouled
        {
            "game_id": "g",
            "period_id": 1,
            "player_id": "p4",
            "event_type": ["pressure", "foul_won"],
            "won": None,
            "counterpress": [True, False],
        }
    )
    lineups = pd.DataFrame(
        {
            "match_id": "g",
            "team_id": ["a", "a", "a", "a", "b"],
            "team_name": ["A", "A", "A", "A", "B"],
            "player_id": ["p1", "p2", "p3", "p4", "p5"],
            "player_name": ["P1", "P2", "P3", "P4", "P5"],
            "player_nickname": None,
            "position": "Center Back",
            "position_group": "Defender",
            "starter": True,
            "minutes": 90.0,
            "start_period": 1,
            "start_seconds": 0.0,
            "end_period": 2,
            "end_seconds": 2700.0,
        }
    )
    con = duckdb.connect()
    tables = {
        "actions": actions,
        "events": events,
        "events_extra": events_extra,
        "event_context": event_context,
    }
    for name, table in {**tables, "lineups": lineups}.items():
        con.register(name, table)
    query = (SQL_DIR / "player_match.sql").read_text()
    return con.execute(query).df().set_index("player_id")


@pytest.mark.parametrize(
    "player, chain, buildup",
    [
        ("p4", 0.3, 0.3),  # an early carry, then someone else's pass: build-up
        ("p1", 0.3, 0.3),  # an ordinary pass: build-up
        ("p2", 0.3, 0.0),  # carry into his own key pass, then the key pass: only set it up
        ("p3", 0.3, 0.0),  # carry into his own shot, then the shot: only finished it
        ("p5", 0.0, 0.0),  # the other team: not involved
    ],
)
def test_xg_chain_and_buildup(player, chain, buildup):
    row = run_player_match().loc[player]
    assert (row["xg_chain"], row["xg_buildup"]) == pytest.approx((chain, buildup))


def test_cards_go_to_the_booked_player():
    players = run_player_match()
    assert players.loc["p1", ["yellow_cards", "red_cards"]].tolist() == [1, 0]
    assert players.drop(index="p1")[["yellow_cards", "red_cards"]].eq(0).all().all()


def test_pressures_and_fouls_won_come_from_events_extra():
    p4 = run_player_match().loc["p4"]
    assert (p4["pressures"], p4["counterpressures"], p4["fouls_won"]) == (1, 1, 1)


@pytest.mark.parametrize(
    "player, passes, by_passes, line_breaking, carries, by_carries",
    [
        ("p1", 1, 3, 1, 0, 0),  # a completed pass bypassing 3: line-breaking
        ("p2", 1, 2, 0, 0, 0),  # only 2 bypassed; his carry has no frame
        ("p4", 0, 0, 0, 1, 5),  # a framed carry: counted as a carry, not a pass
    ],
)
def test_opponents_bypassed_by_passes_and_carries(
    player, passes, by_passes, line_breaking, carries, by_carries
):
    row = run_player_match().loc[player]
    cols = [
        "framed_passes", "opponents_bypassed_by_passes", "line_breaking_passes",
        "framed_carries", "opponents_bypassed_by_carries",
    ]  # fmt: skip
    assert row[cols].tolist() == [passes, by_passes, line_breaking, carries, by_carries]


@pytest.mark.parametrize(
    "player, framed, pressure, between, space",
    [
        ("p2", 1, 1, 1, 2.5),  # 2.5 m from an opponent, behind their midfield; r3 unframed
        ("p3", 1, 0, 0, 4.0),  # 4 m away, level with their back line
        ("p1", 1, 0, 0, 8.0),  # deep, with no midfield behind him: not between the lines
        ("p4", 0, 0, 0, 0.0),  # received nothing
    ],
)
def test_receipts_under_pressure_and_between_the_lines(player, framed, pressure, between, space):
    row = run_player_match().loc[player]
    cols = [
        "framed_receipts", "receipts_under_pressure", "receipts_between_lines", "receipt_space",
    ]  # fmt: skip
    assert row[cols].tolist() == [framed, pressure, between, pytest.approx(space)]
