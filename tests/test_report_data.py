"""Report helpers: team lookup, matches covered, goals and game state."""

import pandas as pd
import pytest

from pitchline.adapters.statsbomb import SILVER_DIR
from pitchline.reports import data


def test_game_state_counts_only_goals_before_the_moment():
    scored = pd.DataFrame(  # A scores in the 1st half, B in the 2nd
        {"match_id": "m", "period": [1, 2], "timestamp_s": [100.0, 50.0],
         "for_team_id": ["A", "B"]}
    )  # fmt: skip
    moments = pd.DataFrame(
        {
            "match_id": "m",
            "team_id": ["A", "A", "B", "A", "B"],
            "period": [1, 1, 1, 2, 2],
            "timestamp_s": [100.0, 101.0, 101.0, 40.0, 60.0],
        }
    )
    # the goal's own shot is at 0-0; then A leads and B trails, until B's equaliser
    expected = ["level", "leading", "trailing", "leading", "level"]
    assert data.game_state(moments, scored).tolist() == expected


pytestmark = pytest.mark.skipif(not SILVER_DIR.exists(), reason="no silver data")


def test_find_team_ignores_case_and_lists_the_names_when_unknown():
    team_id, name = data.find_team("  sPAIN ")
    assert name == "Spain" and team_id in data.teams().index
    with pytest.raises(ValueError, match="England, France"):
        data.find_team("Narnia")


def test_goals_add_up_to_the_scores():
    """Own goals included, for the other side; the shootout left out."""
    teams = data.gold("team_match").set_index(["game_id", "team_id"])["goals_for"]
    counted = data.goals(data.events()).groupby(["match_id", "for_team_id"]).size()
    assert counted.reindex(teams.index, fill_value=0).tolist() == teams.tolist()


def test_every_team_has_its_matches_with_both_formations():
    played = data.gold("team_match").groupby("team_id").size()
    for team_id, n in played.items():
        table = data.matches(team_id)
        assert len(table) == n
        assert table["match_date"].is_monotonic_increasing
        formations = pd.concat([table["formation"], table["opponent_formation"]])
        assert formations.str.fullmatch(r"\d(-\d)+").all()
