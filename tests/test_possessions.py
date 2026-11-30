import pandas as pd
import pytest

from pitchline.metrics.actions import ACTIONS_FILE, POSSESSIONS_FILE
from pitchline.metrics.possessions import PossessionSchema, chains
from pitchline.metrics.spadl import fill_possessions
from pitchline.metrics.vaep import goals


def match(*rows):
    """(events, actions) of one game from (possession, possession team, team, type, result)
    rows, an optional 6th item being the period; actions are one second and 10 m apart."""
    rows = [(*r, 1) if len(r) == 5 else r for r in rows]
    actions = pd.DataFrame(
        {
            "game_id": "g",
            "action_id": range(len(rows)),
            "period_id": [r[5] for r in rows],
            "time_seconds": [float(i) for i in range(len(rows))],
            "team_id": [r[2] for r in rows],
            "possession_id": [r[0] for r in rows],
            "possession_team_id": [r[1] for r in rows],
            "start_x": [10.0 * i for i in range(len(rows))],
            "start_y": 34.0,
            "type_name": [r[3] for r in rows],
            "result_name": [r[4] for r in rows],
            "xt": 0.01,
            "vaep_value": 0.02,
        }
    )
    events = actions.rename(columns={"game_id": "match_id", "period_id": "period"})
    return events[["match_id", "possession_id", "possession_team_id", "period"]], actions


def test_fill_possessions_takes_the_previous_one_and_the_next_at_the_start():
    events = pd.DataFrame(
        {
            "possession_id": pd.array([None, 1, None, 2, None], dtype="Int64"),
            "possession_team_id": [None, "a", None, "b", None],
        }
    )
    filled = fill_possessions(events)
    assert filled["possession_id"].tolist() == [1, 1, 1, 2, 2]
    assert filled["possession_team_id"].tolist() == ["a", "a", "a", "b", "b"]


def test_fill_possessions_fails_when_the_provider_has_none():
    events = pd.DataFrame({"possession_id": pd.array([None, None], dtype="Int64")})
    with pytest.raises(NotImplementedError):
        fill_possessions(events)


def test_chains_count_only_the_possession_teams_actions():
    events, actions = match(
        (1, "a", "a", "pass", "success"),
        (1, "a", "b", "clearance", "success"),
        (1, "a", "a", "pass", "fail"),
        (2, "b", "b", "pass", "success"),
    )
    first = chains(events, actions).iloc[0]
    assert (first["team_id"], first["n_actions"], first["duration"]) == ("a", 2, 2.0)
    assert (first["xt"], first["vaep"]) == pytest.approx((0.02, 0.04))


def test_possession_without_own_actions_is_kept_with_figures_missing():
    events, actions = match((1, "a", "a", "pass", "fail"), (3, "a", "a", "pass", "success"))
    events = pd.concat([events, events.iloc[[0]].assign(possession_id=2, possession_team_id="b")])
    empty = chains(events, actions).set_index("possession_id").loc[2]
    assert empty["n_actions"] == 0
    assert empty[["duration", "start_zone", "end_type", "vaep"]].isna().all()


def test_start_zone_is_where_the_first_own_action_starts():
    events, actions = match((1, "a", "a", "pass", "success"), (1, "a", "a", "shot", "fail"))
    actions.loc[0, ["start_x", "start_y"]] = [104.0, 34.0]  # in front of the opponent's goal
    assert chains(events, actions).loc[0, "start_zone"] == 59


@pytest.mark.parametrize(
    "teams, expected",
    [
        ("aba", 1),  # cleared and won back
        ("abba", 1),  # consecutive touches by the other team count once
        ("ababa", 2),
        ("aab", 0),  # a touch after the team's last action isn't in the middle
    ],
)
def test_interruptions_count_runs_of_opponent_touches_in_the_middle(teams, expected):
    events, actions = match(*[(1, "a", t, "pass", "success") for t in teams])
    assert chains(events, actions).loc[0, "n_interruptions"] == expected


@pytest.mark.parametrize(
    "first, following, expected",
    [
        ([("a", "shot", "success")], ("b", "pass", 1), "goal"),
        ([("a", "pass", "fail"), ("b", "shot", "success")], ("a", "pass", 1), "turnover"),
        ([("a", "shot", "fail")], ("b", "goalkick", 1), "shot"),
        ([("a", "pass", "offside")], ("b", "freekick_short", 1), "offside"),
        ([("a", "pass", "success")], ("b", "pass", 2), "period_end"),
        ([("a", "pass", "success")], ("a", "freekick_short", 1), "foul"),
        ([("a", "pass", "fail")], ("b", "throw_in", 1), "out_of_play"),
        ([("a", "keeper_save", "success")], ("a", "pass", 1), "retained"),
        ([("a", "pass", "fail")], ("b", "pass", 1), "turnover"),
    ],
)
def test_end_type(first, following, expected):
    team, kind, period = following
    events, actions = match(
        *[(1, "a", t, kind_, result) for t, kind_, result in first],
        (2, team, team, kind, "success", period),
    )
    assert chains(events, actions).loc[0, "end_type"] == expected


gold = pytest.mark.skipif(not POSSESSIONS_FILE.exists(), reason="no gold data, run `make actions`")


@pytest.fixture(scope="module")
def tables():
    return pd.read_parquet(ACTIONS_FILE), pd.read_parquet(POSSESSIONS_FILE)


@gold
def test_possessions_pass_the_schema_and_run_1_to_n(tables):
    _, possessions = tables
    PossessionSchema.validate(possessions)
    numbers = possessions.groupby("game_id")["possession_id"]
    assert (numbers.min() == 1).all()
    assert (numbers.max() == numbers.size()).all()


@gold
def test_every_action_belongs_to_a_possession(tables):
    actions, possessions = tables
    keys = ["game_id", "possession_id"]
    linked = actions[keys].merge(possessions[keys], how="left", indicator=True)
    assert (linked["_merge"] == "both").all()


@gold
def test_goal_possessions_match_the_final_score(tables, matches):
    actions, possessions = tables
    play = possessions[possessions["period_id"] < 5]  # shootout goals don't count
    scored = play[play["end_type"] == "goal"].groupby(["game_id", "team_id"]).size()
    # a few goals come within the opponent's possession (won the ball and scored at once)
    in_play = actions[actions["period_id"] < 5]
    goal, _ = goals(in_play)
    quick = in_play[goal & (in_play["team_id"] != in_play["possession_team_id"])]
    total = scored.add(quick.groupby(["game_id", "team_id"]).size(), fill_value=0)
    for m in matches:
        game = str(m["match_id"])
        home = total.get((game, str(m["home_team"]["home_team_id"])), 0)
        away = total.get((game, str(m["away_team"]["away_team_id"])), 0)
        assert (home, away) == (m["home_score"], m["away_score"]), game
