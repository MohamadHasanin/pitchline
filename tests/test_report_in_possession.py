"""The in-possession pages: the data behind each chart, and that both pages render."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import context, in_possession, style


def test_short_names():
    assert in_possession.short_name("Rodri") == "Rodri"
    assert in_possession.short_name("Lamine Yamal") == "Yamal"


def test_the_pitch_puts_the_left_wing_on_the_left():
    """Data has y = 0 on the attacking team's left: top of a full pitch attacking right, left of
    a half pitch attacking up."""
    fig, (full, half) = plt.subplots(1, 2)
    style.draw_pitch(full)
    style.draw_pitch(half, half=True)
    assert full.transData.transform((50, 0))[1] > full.transData.transform((50, 68))[1]
    # a vertical pitch swaps the axes: matplotlib's x is the data's y
    assert half.transData.transform((0, 90))[0] < half.transData.transform((68, 90))[0]
    plt.close(fig)


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module", params=["Spain", "England"])
def ctx(request):
    return context.build(request.param)


def test_usual_xi_is_a_keeper_and_ten_outfield_players(ctx):
    xi = in_possession.usual_xi(ctx)
    assert len(xi) == 11 and (xi["position_group"] == "Goalkeeper").sum() == 1


def test_network_edges_are_passes_between_the_xi(ctx):
    nodes, edges = in_possession.network(ctx)
    assert set(edges["a"]) | set(edges["b"]) <= set(nodes.index)
    assert (edges["a"] < edges["b"]).all()  # one edge per pair, either way
    # each pass counts once for its passer and once for its receiver
    assert nodes["passes"].sum() == 2 * edges["passes"].sum()
    assert nodes[["start_x", "start_y"]].notna().all().all()


def test_build_up_has_one_row_per_match(ctx):
    table = in_possession.build_up_by_opponent(ctx)
    assert len(table) == len(ctx.matches)
    assert table["completion"].between(0, 1).all() and table["line"].notna().all()


def test_both_pages_render_with_the_credit(ctx):
    for page in (in_possession.build_up_page, in_possession.progression_page):
        fig = page(ctx)
        texts = [t.get_text() for t in fig.texts]
        assert any(t.startswith("Data: StatsBomb") for t in texts)
        assert np.isfinite(ctx.minutes)
        plt.close(fig)
