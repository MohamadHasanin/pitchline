import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR, run

TABLES = ("shots", "passes", "player_match", "team_match")
SHOTS = ("shot", "shot_penalty", "shot_freekick")
PASSES = (
    "pass", "cross", "throw_in", "freekick_short", "freekick_crossed",
    "corner_short", "corner_crossed", "goalkick",
)  # fmt: skip

pytestmark = pytest.mark.skipif(
    not all((GOLD_DIR / f"{t}.parquet").exists() for t in TABLES),
    reason="no gold tables, run `make pipeline`",
)


@pytest.fixture(scope="module")
def gold():
    """The four SQL tables plus the actions they come from, outside the shootout."""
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
