import json

import pandas as pd
import pytest

from pitchline.adapters.statsbomb import SILVER_DIR
from pitchline.gold.run import GOLD_DIR, run

TABLES = ("shots", "passes", "player_match", "player_totals", "team_match")
SHOTS = ("shot", "shot_penalty", "shot_freekick")
PASSES = (
    "pass", "cross", "throw_in", "freekick_short", "freekick_crossed",
    "corner_short", "corner_crossed", "goalkick",
)  # fmt: skip
MIN_MINUTES = 180  # as in player_totals.sql
COUNTS = {  # player_match column -> SPADL type
    "tackles": "tackle",
    "interceptions": "interception",
    "clearances": "clearance",
    "saves": "keeper_save",
    "claims": "keeper_claim",
    "punches": "keeper_punch",
    "pick_ups": "keeper_pick_up",
}

pytestmark = pytest.mark.skipif(
    not all((GOLD_DIR / f"{t}.parquet").exists() for t in TABLES),
    reason="no gold tables, run `make pipeline`",
)


@pytest.fixture(scope="module")
def gold():
    """The SQL tables, plus the actions they come from and those outside the shootout."""
    tables = {t: pd.read_parquet(GOLD_DIR / f"{t}.parquet") for t in (*TABLES, "actions")}
    tables["play"] = tables["actions"][tables["actions"]["period_id"] < 5]
    return tables


def test_runner_writes_one_table_per_sql_file(tmp_path):
    sql = tmp_path / "sql"
    sql.mkdir()
    (sql / "count.sql").write_text("SELECT count(*) AS n FROM actions;\n")  # ';' is allowed
    assert run(sql, tmp_path) == [tmp_path / "count.parquet"]
    assert pd.read_parquet(tmp_path / "count.parquet")["n"].item() > 0
    assert not list(tmp_path.glob("*.tmp"))


def test_shots_are_the_spadl_shots(gold):
    shots, actions = gold["shots"], gold["actions"]
    assert len(shots) == actions["type_name"].isin(SHOTS).sum()
    assert not shots.duplicated(["game_id", "event_id"]).any()
    assert shots.loc[shots["period_id"] < 5, "vaep"].notna().all()


def test_passes_are_the_spadl_passes(gold):
    passes, actions = gold["passes"], gold["actions"]
    assert len(passes) == actions["type_name"].isin(PASSES).sum()
    assert not passes.duplicated(["game_id", "action_id"]).any()
    assert passes["player_position_group"].notna().all()


def test_player_match_agrees_with_actions_shots_and_passes(gold):
    players, play = gold["player_match"], gold["play"]
    shots = gold["shots"][gold["shots"]["period_id"] < 5]
    passes = gold["passes"]
    assert players["actions"].sum() == len(play)
    assert players["goals"].sum() == shots["is_goal"].sum()
    assert players["xg"].sum() == pytest.approx(shots["xg"].sum())
    assert players["passes_completed"].sum() == passes["is_complete"].sum()
    # the progressive rule is written in both files; they must agree
    assert (
        players["progressive_passes"].sum()
        == (passes["is_complete"] & passes["is_progressive"]).sum()
    )
    assert players["vaep"].sum() == pytest.approx(play["vaep_value"].sum())


def test_team_match_has_both_sides_of_every_match(gold, matches):
    teams = gold["team_match"]
    assert len(teams) == 2 * len(matches)
    assert (teams.groupby("game_id")["is_home"].sum() == 1).all()
    both = teams.merge(
        teams,
        left_on=["game_id", "opponent_id"],
        right_on=["game_id", "team_id"],
        suffixes=("", "_o"),
    )
    assert (both["goals_for"] == both["goals_against_o"]).all()
    assert (both["possession_share"] + both["possession_share_o"]).to_numpy() == pytest.approx(1)


def test_team_match_goals_match_the_final_score(gold, matches):
    home = gold["team_match"][gold["team_match"]["is_home"]].set_index("game_id")
    for m in matches:
        row = home.loc[str(m["match_id"])]
        assert (row["goals_for"], row["goals_against"]) == (m["home_score"], m["away_score"])


def test_team_match_agrees_with_player_match(gold):
    keys = ["game_id", "team_id"]
    players = gold["player_match"].groupby(keys)[["shots", "xg", "passes", "vaep"]].sum()
    teams = gold["team_match"].set_index(keys).join(players, suffixes=("", "_players"))
    assert (teams["shots"] == teams["shots_players"]).all()
    assert (teams["passes"] == teams["passes_players"]).all()
    assert teams["xg_for"].to_numpy() == pytest.approx(teams["xg"].to_numpy())
    assert teams["vaep"].to_numpy() == pytest.approx(teams["vaep_players"].to_numpy())


def test_player_match_defensive_and_keeper_counts_are_the_spadl_ones(gold):
    for column, spadl_type in COUNTS.items():
        assert gold["player_match"][column].sum() == (gold["play"]["type_name"] == spadl_type).sum()


def test_keepers_concede_every_goal_from_the_opponents_shots(gold):
    keepers = gold["player_match"][gold["player_match"]["position_group"] == "Goalkeeper"]
    conceded = keepers.groupby(["game_id", "team_id"])["goals_conceded"].sum()
    teams = gold["team_match"].set_index(["game_id", "team_id"])
    shots = gold["shots"][(gold["shots"]["period_id"] < 5) & gold["shots"]["is_goal"]]
    from_shots = shots.groupby(["game_id", "team_id"]).size()  # goals scored from shots
    for (game, team), row in teams.iterrows():
        assert conceded[(game, team)] == from_shots.get((game, row["opponent_id"]), 0)


def test_player_totals_hold_every_player_with_enough_minutes(gold):
    totals = gold["player_totals"]
    minutes = gold["player_match"].groupby("player_id")["minutes"].sum()
    assert set(totals["player_id"]) == set(minutes[minutes >= MIN_MINUTES].index)
    assert totals["player_id"].is_unique


def test_player_totals_add_up_to_player_match(gold):
    columns = [
        "minutes", "goals", "xg", "passes", "xt", "vaep", *COUNTS, "goals_conceded",
        "backward_passes", "backward_passes_completed", "backward_xt_following",
        "xg_chain", "xg_buildup", "assists", "key_passes", "xa", "yellow_cards", "red_cards",
    ]  # fmt: skip
    sums = gold["player_match"].groupby("player_id")[columns].sum()
    totals = gold["player_totals"].set_index("player_id")
    for column in columns:
        assert totals[column].to_numpy() == pytest.approx(sums.loc[totals.index, column].to_numpy())


def test_per_90_is_total_over_minutes(gold):
    totals = gold["player_totals"]
    for column in totals.columns[totals.columns.str.endswith("_p90")]:
        if "_padj" not in column:
            raw = totals[column.removesuffix("_p90")]
            assert totals[column].to_numpy() == pytest.approx(
                (raw / totals["minutes"] * 90).to_numpy()
            )


def test_possession_adjustment_is_applied_match_by_match(gold):
    """Rebuilt from player_match and team_match: each match's value x 0.5 / possession share
    (own for attacking columns, the opponent's for defensive ones), summed, per 90."""
    attacking = ["goals", "xg", "shots", "passes_completed", "progressive_passes", "xt"]
    defensive = ["tackles", "interceptions", "clearances"]
    share = gold["team_match"][["game_id", "team_id", "possession_share"]]
    matches = gold["player_match"].merge(share, on=["game_id", "team_id"])
    matches[attacking] = matches[attacking].mul(0.5 / matches["possession_share"], axis=0)
    matches[defensive] = matches[defensive].mul(0.5 / (1 - matches["possession_share"]), axis=0)
    adjusted = matches.groupby("player_id")[attacking + defensive].sum()
    totals = gold["player_totals"].set_index("player_id")
    for column in attacking + defensive:
        expected = adjusted.loc[totals.index, column] / totals["minutes"] * 90
        assert totals[f"{column}_padj_p90"].to_numpy() == pytest.approx(expected.to_numpy())
    assert "vaep_padj_p90" not in totals.columns  # VAEP is never adjusted


def test_save_pct_is_set_for_keepers_only(gold):
    totals = gold["player_totals"]
    keepers = totals[totals["position_group"] == "Goalkeeper"]
    assert totals["save_pct"].notna().equals(totals["position_group"] == "Goalkeeper")
    expected = keepers["saves"] / (keepers["saves"] + keepers["goals_conceded"])
    assert keepers["save_pct"].to_numpy() == pytest.approx(expected.to_numpy())
    assert keepers["save_pct"].between(0, 1).all()


def test_pass_direction_follows_the_5_metre_rule(gold):
    passes = gold["passes"]
    along = passes["end_x"] - passes["start_x"]
    assert ((passes["direction"] == "forward") == (along > 5)).all()
    assert ((passes["direction"] == "backward") == (along < -5)).all()


def test_xt_following_is_the_teams_next_three_actions(gold):
    actions = gold["actions"].sort_values(["game_id", "action_id"])
    team_xt = actions.groupby(["game_id", "possession_id", "team_id"])["xt"]
    following = sum(team_xt.shift(-k).fillna(0) for k in (1, 2, 3)).rename("expected")
    passes = gold["passes"].merge(
        actions[["game_id", "action_id"]].join(following), on=["game_id", "action_id"]
    )
    assert passes["xt_following"].to_numpy() == pytest.approx(passes["expected"].to_numpy())


def test_backward_pass_figures_agree_with_passes(gold):
    passes = gold["passes"]
    back = passes[~passes["from_set_piece"] & (passes["direction"] == "backward")]
    back = back[back["period_id"] < 5]
    completed = back[back["is_complete"]]
    players = gold["player_match"]
    assert players["backward_passes"].sum() == len(back)
    assert players["backward_passes_completed"].sum() == len(completed)
    assert players["backward_xt_following"].sum() == pytest.approx(completed["xt_following"].sum())


def test_xg_chain_covers_the_teams_xg_and_buildup_stays_within_it(gold):
    players = gold["player_match"]
    assert (players["xg_buildup"] <= players["xg_chain"] + 1e-9).all()
    chain = players.groupby(["game_id", "team_id"])["xg_chain"].sum()
    teams = gold["team_match"].set_index(["game_id", "team_id"])
    assert (teams["xg_for"] <= chain.loc[teams.index] + 1e-9).all()
    shots = gold["shots"][gold["shots"]["period_id"] < 5]
    own_xg = shots.groupby(["game_id", "player_id"])["xg"].sum()
    assert (
        players.set_index(["game_id", "player_id"]).loc[own_xg.index, "xg_chain"] >= own_xg - 1e-9
    ).all()


@pytest.fixture(scope="module")
def events():
    """Silver events outside the shootout, with the extra fields these tests read."""
    events = pd.read_parquet(SILVER_DIR)
    events = events[events["period"] < 5]
    extra = events["extra"].map(json.loads)
    return events.assign(
        card=extra.map(lambda d: d.get("card")),
        key_pass_id=extra.map(lambda d: d.get("key_pass_id")),
    )


def test_assists_and_key_passes_come_from_completed_passes(gold, events):
    passes = gold["passes"]
    assert not (passes["is_key_pass"] & ~passes["is_complete"]).any()
    assert (passes["is_assist"] <= passes["is_key_pass"]).all()
    assert ((passes["xa"] > 0) <= passes["is_key_pass"]).all()
    set_up = events[(events["event_type"] == "shot") & events["key_pass_id"].notna()]
    assert passes["xa"].sum() == pytest.approx(set_up["xg"].sum())  # each shot's xG, once


def test_player_match_assists_agree_with_passes(gold):
    players, passes = gold["player_match"], gold["passes"]
    assert players["assists"].sum() == passes["is_assist"].sum()
    assert players["key_passes"].sum() == passes["is_key_pass"].sum()
    assert players["xa"].sum() == pytest.approx(passes["xa"].sum())


def test_cards_count_every_yellow_and_sending_off(gold, events):
    """Team totals hold every card, bench included; players only those who played."""
    cards = events[events["event_type"] == "card"]
    yellows = cards["card"].isin(["first_yellow", "second_yellow"]).sum()
    reds = cards["card"].isin(["red", "second_yellow"]).sum()
    teams, players = gold["team_match"], gold["player_match"]
    assert (teams["yellow_cards"].sum(), teams["red_cards"].sum()) == (yellows, reds)
    played = cards.set_index(["match_id", "player_id"]).index.isin(
        players.set_index(["game_id", "player_id"]).index
    )
    bench = cards[~played]
    assert (
        teams["yellow_cards"].sum() - players["yellow_cards"].sum()
        == bench["card"].isin(["first_yellow", "second_yellow"]).sum()
    )
    assert (
        teams["red_cards"].sum() - players["red_cards"].sum()
        == bench["card"].isin(["red", "second_yellow"]).sum()
    )
