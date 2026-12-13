"""The out-of-possession page: the block, regains, per-match bars, and that it renders."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import charts, context, out_of_possession, profile, style


def test_block_is_the_average_shape():
    rows = pd.DataFrame({"defensive_line_height": [40.0, 44.0], "team_length": [20.0, 24.0],
                         "team_width": [30.0, 36.0]})  # fmt: skip
    assert out_of_possession.block(rows) == {"line": 42.0, "length": 22.0, "width": 33.0}


def test_regains_are_recoveries_and_interceptions():
    acts = pd.DataFrame({"team_id": "a", "type_name": ["interception", "tackle"],
                         "start_x": [60.0, 70.0], "start_y": [10.0, 20.0]})  # fmt: skip
    extra = pd.DataFrame({"team_id": "a", "event_type": ["recovery", "pressure"],
                          "x": [30.0, 40.0], "y": [5.0, 6.0]})  # fmt: skip
    assert sorted(profile.regains(acts, extra)["x"]) == [30.0, 60.0]


def test_clip_keeps_a_shape_inside_the_pitch():
    fig, ax = plt.subplots()
    style.draw_pitch(ax)
    patch = ax.add_patch(plt.Circle((0, 0), 10))
    charts.clip_to_pitch(ax, patch)
    # matplotlib turns a rectangle into a clip box, in display units
    box = patch.get_clip_box()
    corners = ax.transData.transform([(0, 0), (105, 68)])
    assert sorted([box.x0, box.x1]) == pytest.approx(sorted(corners[:, 0]))
    assert sorted([box.y0, box.y1]) == pytest.approx(sorted(corners[:, 1]))
    plt.close(fig)


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module", params=["Spain", "England"])
def ctx(request):
    return context.build(request.param)


def test_match_bars_show_each_match_by_opponent_code(ctx):
    fig, ax = plt.subplots()
    charts.match_bars(ax, ctx, "ppda", "PPDA")
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == [style.TEAM_CODES[o] for o in ctx.matches["opponent"]]  # date order
    assert "median" in ax.get_title(loc="left")
    plt.close(fig)


def test_page_renders_with_the_credit(ctx):
    fig = out_of_possession.page(ctx)
    assert any(t.get_text().startswith("Data: StatsBomb") for t in fig.texts)
    plt.close(fig)
