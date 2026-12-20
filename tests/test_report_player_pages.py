"""The player profile: the player context, his form and comparison tables, and that the 4
pages render for a player of each family."""

import matplotlib.pyplot as plt
import pytest
from matplotlib.text import Text

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import context, player_pages, players, positions, profile

pytestmark = pytest.mark.skipif(not (GOLD_DIR / "player_totals.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def shared():
    return profile.tables(), players.build()


def test_player_context_holds_his_rows_and_his_family(shared):
    tables, profiled = shared
    ctx = context.build_player("Toni Kroos", tables, profiled)
    assert (ctx.team, ctx.family) == ("Germany", positions.CM)
    assert (ctx.of("actions")["player_id"] == ctx.player_id).all()
    assert ctx.matches["match_date"].is_monotonic_increasing
    assert ctx.matches["minutes"].sum() == pytest.approx(ctx.minutes)
    assert ctx.place("key_passes_p90") == (1, 54)  # the most of the 54 central midfielders


def test_form_and_comparison_tables(shared):
    ctx = context.build_player("Toni Kroos", *shared)
    form = player_pages.form(ctx)
    assert len(form) == len(ctx.matches) and form["opponent"].str.len().eq(3).all()
    table = player_pages.comparison(ctx)
    assert len(table) == players.SIMILAR and "Toni Kroos" not in set(table["player"])
    assert table["similarity"].is_monotonic_decreasing


@pytest.mark.parametrize("family", positions.FAMILIES)
def test_four_pages_render_for_the_best_player_of_each_family(shared, family):
    tables, profiled = shared
    ranked = profiled.table[(profiled.table["family"] == family) & profiled.table["ranked"]]
    ctx = context.build_player(ranked["overall"].idxmax(), tables, profiled)
    pages = player_pages.profile_pages(ctx)
    assert len(pages) == 4
    for fig in pages:
        assert any(t.get_text().startswith("Data: StatsBomb") for t in fig.texts)
        plt.close(fig)


def test_on_the_ball_page_skips_role_metrics_he_has_no_value_for(shared):
    """Dovbyk's role metrics include one he has too few attempts for: no 'nan' tile."""
    ctx = context.build_player("Artem Dovbyk", *shared)
    fig = player_pages.ball_page(ctx)
    texts = [t.get_text() for t in fig.findobj(Text)]
    assert texts and not any(t == "nan" for t in texts)
    plt.close(fig)
