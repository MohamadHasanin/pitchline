import json

import pandas as pd
import pytest

from pitchline.adapters.statsbomb import FRAMES_DIR, SILVER_DIR
from pitchline.gold.run import GOLD_DIR, run
from pitchline.metrics.events_extra import EventsExtraSchema

TABLES = ("shots", "passes", "player_match", "player_totals", "team_match")
SHOTS = ("shot", "shot_penalty", "shot_freekick")
PASSES = (
    "pass", "cross", "throw_in", "freekick_short", "freekick_crossed",
    "corner_short", "corner_crossed", "goalkick",
)  # fmt: skip
MIN_MINUTES = 180  # as in player_totals.sql
MIN_FRAMED = 50  # as in player_totals.sql
FRAMED = [  # player_match 360 counts (step 4)
    "framed_passes", "opponents_bypassed_by_passes", "line_breaking_passes", "framed_carries",
    "opponents_bypassed_by_carries", "framed_receipts", "receipts_under_pressure",
    "receipts_between_lines",
]  # fmt: skip
ON_BALL = [  # player_match columns built from SPADL actions in step 8
    "npg", "npxg", "penalties", "penalties_scored", "take_ons", "take_ons_completed",
    "progressive_carries", "carry_distance", "passes_into_final_third", "passes_into_box",
    "crosses_completed", "long_balls", "long_balls_completed", "touches_in_box",
    "fouls_committed", "bad_touches",
]  # fmt: skip
EXTRA = {  # player_match column -> events_extra filter
    "pressures": "event_type == 'pressure'",
    "counterpressures": "event_type == 'pressure' and counterpress",
    "recoveries": "event_type == 'recovery'",
    "fouls_won": "event_type == 'foul_won'",
    "dispossessed": "event_type == 'dispossessed'",
    "offsides": "event_type == 'offside'",
    "aerials_won": "event_type == 'aerial_duel' and won == True",
    "aerials_lost": "event_type == 'aerial_duel' and won == False",
}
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
    names = (*TABLES, "actions", "events_extra", "event_context")
    tables = {t: pd.read_parquet(GOLD_DIR / f"{t}.parquet") for t in names}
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


def test_event_context_keeps_most_frames_and_only_real_ones(gold):
    """One row per usable frame: its actor stands at the event (paired events' shared frames
    are left out), so most frames are kept, and every row has a frame."""
    frames = pd.read_parquet(FRAMES_DIR, columns=["match_id", "event_id"]).drop_duplicates()
    context = gold["event_context"]
    keys = set(zip(frames["match_id"], frames["event_id"], strict=True))
    assert set(zip(context["game_id"], context["event_id"], strict=True)) <= keys
    assert len(context) / len(keys) > 0.9


def test_shot_context_comes_from_event_context(gold):
    """Shots with a usable freeze frame carry its columns unchanged; the others have none."""
    cols = ["opponents_in_cone", "nearest_opponent", "keeper_x", "keeper_y"]
    keys = ["game_id", "event_id"]
    shots = gold["shots"].merge(gold["event_context"][keys], on=keys, how="left", indicator=True)
    framed = shots["_merge"] == "both"
    assert framed.mean() > 0.9
    assert shots.loc[~framed, cols].isna().all().all()
    both = gold["shots"].merge(gold["event_context"], on=keys, suffixes=("", "_ctx"))
    for c in cols:
        pd.testing.assert_series_equal(
            both[c], both[f"{c}_ctx"], check_names=False, check_dtype=False
        )


def test_shots_through_more_opponents_have_lower_xg_and_are_blocked_more(gold):
    shots = gold["shots"][gold["shots"]["opponents_in_cone"].notna()]
    open_cone = shots["opponents_in_cone"] <= 1
    assert shots.loc[open_cone, "xg"].mean() > shots.loc[~open_cone, "xg"].mean()
    blocked = shots["result"] == "blocked"
    assert blocked[open_cone].mean() < blocked[~open_cone].mean()


def test_player_360_pass_counts_add_up_to_the_passes(gold):
    passes = gold["passes"][gold["passes"]["period_id"] < 5]
    players = gold["player_match"]
    framed = passes["opponents_bypassed"].notna()
    assert players["framed_passes"].sum() == framed.sum()
    assert players["line_breaking_passes"].sum() == passes["is_line_breaking"].eq(True).sum()
    done = passes["is_complete"]
    bypassed = passes.loc[done, "opponents_bypassed"].sum()
    assert players["opponents_bypassed_by_passes"].sum() == bypassed
    assert passes.loc[~framed, "is_line_breaking"].isna().all()


def test_player_carry_counts_add_up_to_the_framed_carries(gold):
    keys = ["game_id", "event_id"]
    carries = gold["play"][gold["play"]["type_name"] == "dribble"]
    carries = carries.rename(columns={"original_event_id": "event_id"})
    framed = carries.merge(gold["event_context"], on=keys)
    players = gold["player_match"]
    assert players["framed_carries"].sum() == len(framed)
    done = framed["result_name"] == "success"
    assert (
        players["opponents_bypassed_by_carries"].sum()
        == framed.loc[done, "opponents_bypassed"].sum()
    )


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
        *ON_BALL, *EXTRA, *FRAMED,
    ]  # fmt: skip
    sums = gold["player_match"].groupby("player_id")[columns].sum()
    totals = gold["player_totals"].set_index("player_id")
    for column in columns:
        assert totals[column].to_numpy() == pytest.approx(sums.loc[totals.index, column].to_numpy())


def test_360_rates_are_per_framed_event_and_need_enough_of_them(gold):
    totals = gold["player_totals"]
    space = gold["player_match"].groupby("player_id")["receipt_space"].sum()[totals["player_id"]]
    rates = {  # rate -> (numerator, denominator)
        "opponents_bypassed_per_pass": (
            totals["opponents_bypassed_by_passes"],
            totals["framed_passes"],
        ),
        "opponents_bypassed_per_carry": (
            totals["opponents_bypassed_by_carries"],
            totals["framed_carries"],
        ),
        "line_breaking_share": (totals["line_breaking_passes"], totals["framed_passes"]),
        "under_pressure_share": (totals["receipts_under_pressure"], totals["framed_receipts"]),
        "between_lines_share": (totals["receipts_between_lines"], totals["framed_receipts"]),
        "space_on_receipt": (space.to_numpy(), totals["framed_receipts"]),
    }
    for rate, (numerator, denominator) in rates.items():
        enough = denominator >= MIN_FRAMED
        assert totals.loc[~enough, rate].isna().all()
        expected = (numerator / denominator)[enough].to_numpy()
        assert totals.loc[enough, rate].to_numpy() == pytest.approx(expected)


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
    attacking = [
        "goals", "xg", "shots", "passes_completed", "progressive_passes", "xt", "npxg",
        "take_ons_completed", "progressive_carries", "passes_into_final_third", "passes_into_box",
        "touches_in_box",
    ]  # fmt: skip
    defensive = ["tackles", "interceptions", "clearances", "pressures", "recoveries", "aerials_won"]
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


def in_box(x, y):
    """The opponent's penalty area, as in the SQL files."""
    return (x >= 88.5) & y.between(13.84, 54.16)


def test_events_extra_holds_every_extra_silver_event(gold, events):
    extra = EventsExtraSchema.validate(gold["events_extra"])
    raw = events["extra"].map(json.loads)
    kind = raw.map(lambda d: d.get("type"))
    expected = {
        "pressure": (events["event_type"] == "pressure").sum(),
        "recovery": (events["event_type"] == "recovery").sum(),
        "foul_won": (kind == "Foul Won").sum(),
        "dispossessed": (kind == "Dispossessed").sum(),
        "aerial_duel": (raw.map(lambda d: d.get("duel")) == "aerial").sum(),
        "offside": (kind == "Offside").sum() + raw.map(lambda d: "offside_player_id" in d).sum(),
    }
    counts = extra[extra["period_id"] < 5]["event_type"].value_counts()
    assert counts.to_dict() == expected
    assert extra["won"].notna().equals(extra["event_type"] == "aerial_duel")


def test_pass_area_flags_follow_their_rules(gold):
    passes = gold["passes"]
    start, end = (
        in_box(passes["start_x"], passes["start_y"]),
        in_box(passes["end_x"], passes["end_y"]),
    )
    assert passes["into_final_third"].equals((passes["start_x"] < 70) & (passes["end_x"] >= 70))
    assert passes["into_box"].equals(~start & end)
    assert passes["is_long_ball"].equals(passes["length"] >= 32)


def test_player_match_on_ball_stats_agree_with_their_sources(gold):
    players, play, passes = gold["player_match"], gold["play"], gold["passes"]
    shots = gold["shots"][gold["shots"]["period_id"] < 5]
    penalty = shots["shot_type"] == "penalty"
    completed = passes[passes["is_complete"] & (passes["period_id"] < 5)]
    assert players["npg"].sum() == (shots["is_goal"] & ~penalty).sum()
    assert players["npxg"].sum() == pytest.approx(shots.loc[~penalty, "xg"].sum())
    assert players["penalties"].sum() == penalty.sum()
    assert players["take_ons"].sum() == (play["type_name"] == "take_on").sum()
    assert players["passes_into_box"].sum() == completed["into_box"].sum()
    assert players["passes_into_final_third"].sum() == completed["into_final_third"].sum()
    assert players["long_balls"].sum() == passes["is_long_ball"].sum()
    assert players["touches_in_box"].sum() == in_box(play["start_x"], play["start_y"]).sum()


def test_player_match_extra_stats_agree_with_events_extra(gold):
    extra = gold["events_extra"]
    extra = extra[extra["period_id"] < 5]
    for column, rows in EXTRA.items():
        assert gold["player_match"][column].sum() == len(extra.query(rows)), column


def test_player_totals_rates_are_ratios_of_their_totals(gold):
    t = gold["player_totals"]
    rates = {  # rate -> (part, whole); missing when the whole is 0
        "take_on_success": (t["take_ons_completed"], t["take_ons"]),
        "long_ball_completion": (t["long_balls_completed"], t["long_balls"]),
        "aerial_win_rate": (t["aerials_won"], t["aerials_won"] + t["aerials_lost"]),
    }
    for rate, (part, whole) in rates.items():
        expected = (part / whole.where(whole > 0)).to_numpy()
        assert t[rate].to_numpy() == pytest.approx(expected, nan_ok=True), rate


def test_team_match_xg_splits_and_territory_add_up(gold):
    teams = gold["team_match"]
    phases = teams["open_play_xg"] + teams["set_piece_xg"] + teams["penalty_xg"]
    assert phases.to_numpy() == pytest.approx(teams["xg_for"].to_numpy())
    both = teams.merge(
        teams,
        left_on=["game_id", "opponent_id"],
        right_on=["game_id", "team_id"],
        suffixes=("", "_o"),
    )
    assert (both["field_tilt"] + both["field_tilt_o"]).to_numpy() == pytest.approx(1)
    assert (teams["ppda"] > 0).all()
    assert (teams["high_turnovers_ending_in_shot"] <= teams["high_turnovers"]).all()


def test_team_match_totals_agree_with_player_match(gold):
    columns = ["npxg", "penalties", "fouls_committed", "fouls_won", "offsides", "pressures"]
    players = gold["player_match"].groupby(["game_id", "team_id"])[columns].sum()
    teams = gold["team_match"].set_index(["game_id", "team_id"])
    for column in columns:
        assert teams[column].to_numpy() == pytest.approx(
            players.loc[teams.index, column].to_numpy()
        )


def test_team_shape_is_in_range_and_agrees_with_possession_and_pressing(gold):
    teams = gold["team_match"]
    shape = ["defensive_line_height", "defenders_near_ball", "team_length", "team_width"]
    assert teams[[*shape, "pressing_distance"]].notna().all().all()  # every match has frames
    assert teams["defensive_line_height"].between(0, 105).all()
    assert teams["defenders_near_ball"].between(0, 10).all()
    assert (teams["team_length"] <= 105).all() and (teams["team_width"] <= 68).all()
    assert (teams["pressing_distance"] > 0).all()
    # teams that keep the ball, and those that press (low PPDA), hold a higher line
    by_team = teams.groupby("team_id")[["defensive_line_height", "possession_share", "ppda"]]
    corr = by_team.mean().corr()["defensive_line_height"]
    assert corr["possession_share"] > 0.5 and corr["ppda"] < -0.5


def test_player_totals_come_in_a_set_order(gold):
    """By team, minutes (rounded: summed in parallel, equal totals can differ in the 13th
    decimal) and player_id, so every rebuild writes the same rows in the same order."""
    totals = gold["player_totals"]
    key = totals.assign(rounded=totals["minutes"].round(6))
    ordered = key.sort_values(["team_name", "rounded", "player_id"],
                              ascending=[True, False, True])  # fmt: skip
    assert totals["player_id"].tolist() == ordered["player_id"].tolist()
