import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from pitchline.metrics.actions import ACTIONS_FILE
from pitchline.metrics.vaep import goals, labels, values


def actions(*rows, period=1):
    """A small SPADL table from (team, type, result) rows, one second apart."""
    return pd.DataFrame(
        {
            "game_id": "g",
            "period_id": period,
            "time_seconds": np.arange(len(rows), dtype=float),
            "team_id": [r[0] for r in rows],
            "type_name": [r[1] for r in rows],
            "result_name": [r[2] for r in rows],
        }
    )


def test_labels_credit_a_goal_to_the_scorers_and_an_own_goal_to_the_opponent():
    goal = actions(("b", "pass", "success"), ("a", "pass", "success"), ("a", "shot", "success"))
    assert labels(goal)["scores"].tolist() == [False, True, True]
    assert labels(goal)["concedes"].tolist() == [True, False, False]
    own = actions(("b", "pass", "success"), ("a", "bad_touch", "owngoal"))
    assert labels(own)["scores"].tolist() == [True, False]
    assert labels(own)["concedes"].tolist() == [False, True]


def test_labels_stop_at_the_end_of_a_period():
    first = actions(("a", "pass", "success"))
    second = actions(("a", "shot", "success"), period=2)
    assert not labels(pd.concat([first, second], ignore_index=True))["scores"][0]


def test_values_swap_probabilities_when_the_team_changes():
    a = actions(("a", "pass", "success"), ("b", "pass", "success"))
    p = pd.DataFrame({"scores": [0.10, 0.05], "concedes": [0.02, 0.03]})
    v = values(a, p)
    # first action of the period: nothing before it, so its value is its own probabilities
    assert v.loc[0, "offensive_value"] == pytest.approx(0.10)
    assert v.loc[0, "defensive_value"] == pytest.approx(-0.02)
    # for team b, a's P(concedes) is its P(scores) before, and a's P(scores) its P(concedes)
    assert v.loc[1, "offensive_value"] == pytest.approx(0.05 - 0.02)
    assert v.loc[1, "defensive_value"] == pytest.approx(-(0.03 - 0.10))


def test_values_reset_after_a_goal_and_after_a_long_pause():
    a = actions(("a", "shot", "success"), ("b", "pass", "success"), ("b", "pass", "success"))
    a.loc[2, "time_seconds"] = 60.0  # a long pause before the last action
    p = pd.DataFrame({"scores": [0.9, 0.01, 0.02], "concedes": [0.01, 0.01, 0.01]})
    assert values(a, p)["offensive_value"].tolist()[1:] == pytest.approx([0.01, 0.02])


gold = pytest.mark.skipif(not ACTIONS_FILE.exists(), reason="no gold data, run `make actions`")
VAEP = ["offensive_value", "defensive_value", "vaep_value", "p_scores", "p_concedes"]


@pytest.fixture(scope="module")
def table():
    return pd.read_parquet(ACTIONS_FILE)


@gold
def test_vaep_is_set_for_open_play_only(table):
    shootout = table["period_id"] == 5
    assert table.loc[~shootout, VAEP].notna().all().all()
    assert np.isfinite(table.loc[~shootout, VAEP]).all().all()
    assert table.loc[shootout, VAEP].isna().all().all()
    assert table["xt"].notna().all()


@gold
def test_goals_are_valued_high_and_own_goals_low(table):
    goal, own_goal = goals(table)
    assert table.loc[goal, "vaep_value"].mean() > 0.3
    assert table.loc[own_goal, "vaep_value"].mean() < -0.3


@gold
def test_models_rank_held_out_actions_well(table):
    play = table[table["period_id"] < 5]
    y = labels(play)
    assert roc_auc_score(y["scores"], play["p_scores"]) > 0.7
    assert roc_auc_score(y["concedes"], play["p_concedes"]) > 0.7
