"""Our tables against Euro 2024's public figures, to catch errors that every table would share.

Sources, checked 4 December 2026 against verbatim page text (the pages credit UEFA):
- https://en.wikipedia.org/wiki/UEFA_Euro_2024
- https://en.wikipedia.org/wiki/UEFA_Euro_2024_statistics
- https://en.wikipedia.org/wiki/UEFA_Euro_2024_final
- https://en.wikipedia.org/wiki/UEFA_Euro_2024_knockout_stage

Like the sources, penalty shoot-outs are left out of every total: a match decided on
penalties is a draw. Players and teams are matched by StatsBomb ID; names are comments.

Not tested, and why:
- Penalties: the statistics page lists 11 awarded and 8 scored, but its list of scorers leaves
  out Harry Kane's penalty against the Netherlands in the semi-final. We test 12 and 9.
- Assists other than the top one: UEFA credits more passes than StatsBomb, whose assists we
  use (e.g. deflected passes), so its list of players on 2 differs from ours.
- Fouls and total cards: counted differently (StatsBomb records no cards to coaches or staff),
  and the totals couldn't be confirmed from page text.
"""

import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR

TABLES = ("team_match", "player_match", "shots")
SPAIN, ENGLAND = "772", "768"
FINAL = "3943043"

pytestmark = pytest.mark.skipif(
    not all((GOLD_DIR / f"{t}.parquet").exists() for t in TABLES),
    reason="no gold tables, run `make pipeline`",
)


@pytest.fixture(scope="module")
def gold():
    return {t: pd.read_parquet(GOLD_DIR / f"{t}.parquet") for t in TABLES}


def test_51_matches_between_24_teams(gold):
    teams = gold["team_match"]
    assert (teams["game_id"].nunique(), teams["team_id"].nunique()) == (51, 24)


def test_117_goals_of_which_10_own_goals(gold):
    home = gold["team_match"][gold["team_match"]["is_home"]]
    assert (home["goals_for"] + home["goals_against"]).sum() == 117
    scored = gold["shots"].query("period_id < 5 and is_goal")
    assert 117 - len(scored) == 10  # the rest are own goals, which aren't shots


def test_six_players_share_top_scorer_on_3_goals(gold):
    goals = gold["player_match"].groupby("player_id")["goals"].sum()
    top = {
        "10955",  # Harry Kane
        "33234",  # Georges Mikautadze
        "39565",  # Jamal Musiala
        "20750",  # Cody Gakpo
        "28032",  # Ivan Schranz
        "16532",  # Dani Olmo
    }
    assert goals.max() == 3
    assert set(goals[goals == 3].index) == top


def test_lamine_yamal_is_top_assister_with_4(gold):
    assists = gold["player_match"].groupby("player_id")["assists"].sum()
    assert assists.max() == 4
    assert list(assists[assists == 4].index) == ["316046"]  # Lamine Yamal


def test_penalties_outside_shootouts(gold):
    penalties = gold["shots"].query("period_id < 5 and shot_type == 'penalty'")
    assert (len(penalties), penalties["is_goal"].sum()) == (12, 9)
    # the one the public list leaves out: Kane in the semi-final against the Netherlands
    assert "10955" in set(penalties.loc[penalties["is_goal"], "player_id"])


def test_spain_won_all_7_matches_scoring_15_and_conceding_4(gold):
    spain = gold["team_match"].query("team_id == @SPAIN")
    assert (len(spain), (spain["result"] == "W").sum()) == (7, 7)
    assert (spain["goals_for"].sum(), spain["goals_against"].sum()) == (15, 4)


def test_final_spain_2_england_1(gold):
    final = gold["team_match"].query("game_id == @FINAL").set_index("team_id")
    assert (final.loc[SPAIN, "goals_for"], final.loc[ENGLAND, "goals_for"]) == (2, 1)
    assert final.loc[SPAIN, "result"] == "W"
    # bookings: Olmo for Spain; Kane, Stones and Watkins for England; no reds
    assert (final.loc[SPAIN, "yellow_cards"], final.loc[ENGLAND, "yellow_cards"]) == (1, 3)
    assert final["red_cards"].sum() == 0


def test_final_scorers_and_minutes(gold):
    goals = gold["shots"].query("game_id == @FINAL and is_goal and period_id == 2")
    minutes = {
        player: 45 + int(seconds // 60) + 1
        for player, seconds in zip(goals["player_id"], goals["time_seconds"], strict=True)
    }
    assert minutes == {"68574": 47, "39461": 73, "6685": 86}  # Williams, Palmer, Oyarzabal


def test_three_matches_were_decided_on_penalties(gold):
    shootout = gold["shots"].query("period_id == 5")
    scored = shootout[shootout["is_goal"]].groupby(["game_id", "team_id"]).size()
    sides = gold["team_match"].query("game_id in @shootout.game_id")
    sides = sides.assign(
        scored=[
            scored.get((g, t), 0) for g, t in zip(sides["game_id"], sides["team_id"], strict=True)
        ]
    )
    winners = {
        frozenset(match["team_id"]): match.loc[match["scored"].idxmax(), "team_id"]
        for _, match in sides.groupby("game_id")
    }
    portugal, slovenia, france, switzerland = "780", "944", "771", "773"
    assert winners == {
        frozenset({portugal, slovenia}): portugal,  # 3-0
        frozenset({france, portugal}): france,  # 5-3
        frozenset({ENGLAND, switzerland}): ENGLAND,  # 5-3
    }


def test_fastest_goal_bajrami_after_23_seconds(gold):
    first = gold["shots"].query("is_goal and period_id == 1").nsmallest(1, "time_seconds")
    assert first["player_id"].item() == "32030"  # Nedim Bajrami, Albania vs Italy
    assert first["time_seconds"].item() == pytest.approx(23, abs=2)
