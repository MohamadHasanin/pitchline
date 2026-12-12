"""The chances page: shots for and against, their sources, and that it renders."""

import matplotlib.pyplot as plt
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import chances, context

pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module", params=["Spain", "England"])
def ctx(request):
    return context.build(request.param)


def test_shots_against_are_the_opponents_xg(ctx):
    mine = ctx.tables["team_match"].query("team_id == @ctx.team_id")
    assert chances.shots_against(ctx)["xg"].sum() == pytest.approx(mine["xg_against"].sum())


def test_sources_split_xg_as_team_match_does(ctx):
    """Penalties and set pieces (within 15 s of the restart) match team_match's own split."""
    shots = ctx.of("shots")
    source = chances.sources(shots, ctx)
    assert set(source) <= set(chances.SOURCES)
    xg = shots.groupby(source)["xg"].sum()
    mine = ctx.tables["team_match"].query("team_id == @ctx.team_id")
    assert xg.get("set piece", 0) == pytest.approx(mine["set_piece_xg"].sum())
    assert xg.get("penalty", 0) == pytest.approx(mine["penalty_xg"].sum())


def test_page_renders_with_the_credit(ctx):
    fig = chances.page(ctx)
    assert any(t.get_text().startswith("Data: StatsBomb") for t in fig.texts)
    plt.close(fig)
