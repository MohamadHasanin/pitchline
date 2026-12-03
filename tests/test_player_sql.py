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
            "result_name": "fail",  # the shot is missed; passes and carries don't matter here
            "xt": 0.0,
            "offensive_value": 0.0,
            "defensive_value": 0.0,
            "vaep_value": 0.0,
        }
    )
    events = pd.DataFrame(
        {
            "match_id": "g",
            "event_id": [*actions["original_event_id"], "c1"],
            "event_type": ["carry", "pass", "carry", "pass", "carry", "shot", "card"],
            "period": 1,
            "player_id": [*actions["player_id"], "p1"],
            "xg": [None] * 5 + [0.3, None],
            "extra": ["{}"] * 6 + ['{"card": "first_yellow"}'],  # p1 is booked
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
    tables = {"actions": actions, "events": events, "events_extra": events_extra}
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
