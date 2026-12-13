"""The set pieces and game state page: corner routines, match phases, game state."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import context, set_pieces


def test_routine_rates_count_corners_followed_by_a_shot():
    corners = pd.DataFrame({"routine": ["short", "short", "far side", "central"],
                            "shot_followed": [True, False, True, False]})  # fmt: skip
    table = set_pieces.routines(corners)
    assert list(table.index) == list(set_pieces.ROUTINES)
    assert table.loc["short", ["corners", "shots"]].tolist() == [2, 1]
    assert table.loc["short", "rate"] == 0.5
    assert pd.isna(table.loc["near side", "rate"])  # not used


def test_phases_put_stoppage_time_in_the_phase_before():
    period = pd.Series([1, 1, 1, 2, 2, 3, 4])
    seconds = pd.Series([899.0, 900.0, 3000.0, 0.0, 3000.0, 60.0, 60.0])  # 50' is 45+5
    assert set_pieces.phase(period, seconds).tolist() == [
        "0-15", "15-30", "30-45+", "45-60", "75-90+", "extra time", "extra time"]  # fmt: skip


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


# the Czech Republic took no direct free-kick shot: an empty map must still draw
@pytest.fixture(scope="module", params=["Spain", "England", "Czech Republic"])
def ctx(request):
    return context.build(request.param)


def test_every_corner_has_one_routine(ctx):
    corners = set_pieces.corners(ctx)
    passes = ctx.of("passes")
    assert len(corners) == passes["pass_type"].isin(["corner_short", "corner_crossed"]).sum()
    assert set(corners["routine"]) <= set(set_pieces.ROUTINES)
    assert set_pieces.routines(corners)["corners"].sum() == len(corners)


def test_phases_and_states_add_up_to_the_npxg(ctx):
    shots = ctx.of("shots")
    npxg = shots.loc[shots["shot_type"] != "penalty", "xg"].sum()
    assert set_pieces.by_phase(ctx)["for"].sum() == pytest.approx(npxg)
    state = set_pieces.by_state(ctx)
    assert state["minutes"].sum() == pytest.approx(ctx.minutes)
    assert (state["for"].fillna(0) * state["minutes"] / 90).sum() == pytest.approx(npxg)


def test_set_piece_xg_by_match_is_team_matchs(ctx):
    mine = ctx.tables["team_match"].query("team_id == @ctx.team_id")
    by_match = set_pieces.set_piece_by_match(ctx)
    assert by_match["for"].sum() == pytest.approx(mine["set_piece_xg"].sum())
    assert len(by_match) == len(ctx.matches)


def test_page_renders_with_the_credit(ctx):
    fig = set_pieces.page(ctx)
    assert any(t.get_text().startswith("Data: StatsBomb") for t in fig.texts)
    plt.close(fig)
