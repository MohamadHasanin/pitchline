"""The report style parts: fonts, team colours, ranking and the 24-team strip."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib import font_manager

from pitchline.adapters.statsbomb import LINEUPS_DIR
from pitchline.reports import style


def test_inter_is_the_bundled_font():
    path = font_manager.findfont(font_manager.FontProperties(family=style.FONT))
    assert style.FONTS_DIR in Path(path).parents
    assert (style.FONTS_DIR / "OFL.txt").exists()  # the licence travels with the font


@pytest.mark.skipif(not LINEUPS_DIR.exists(), reason="no silver data, run `make silver` first")
def test_every_team_has_a_colour():
    teams = pd.read_parquet(LINEUPS_DIR, columns=["team_name"])["team_name"]
    assert set(teams) == set(style.TEAM_COLOURS) == set(style.TEAM_CODES)
    assert all(len(code) == 3 for code in style.TEAM_CODES.values())


@pytest.mark.parametrize(
    "n, text", [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (13, "13th"),
                (21, "21st"), (24, "24th")],
)  # fmt: skip
def test_ordinal(n, text):
    assert style.ordinal(n) == text


def test_rank_by_quality_or_from_the_highest():
    values = pd.Series({"a": 10.0, "b": 30.0, "c": 20.0, "d": 30.0})
    assert style.rank(values, "a", higher_is_better=True) == 4
    assert style.rank(values, "a", higher_is_better=False) == 1  # e.g. PPDA: lower is better
    assert style.rank(values, "c") == 3  # style measure: ranked from the highest
    assert style.rank(values, "d") == 1  # ties share the higher place


def test_swarm_dots_never_overlap():
    x = np.array([1.0, 1.01, 1.02, 1.03, 2.0, 2.01, 5.0])
    offsets = style.swarm(x, width_pt=400, size_pt=9)
    pos = (x - x.min()) / np.ptp(x) * 400
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            assert abs(pos[i] - pos[j]) >= 9 or offsets[i] != offsets[j]


def test_page_credits_statsbomb_and_the_strip_labels_the_team():
    values = pd.Series(np.linspace(1, 24, 24), index=[f"t{i}" for i in range(24)])
    style.TEAM_COLOURS["t5"] = "#C60B1E"
    try:
        fig, grid = style.page("t5", "Title", "Subtitle", matches=7, minutes=665)
        style.team_strip(fig.add_subplot(grid[0:3, 0:6]), values, "t5", "Measure", "{:.0f}")
        texts = [t.get_text() for t in fig.findobj(lambda a: hasattr(a, "get_text"))]
        assert any("Data: StatsBomb" in t and "7 matches" in t for t in texts)
        assert "6 · 19th of 24" in texts  # ranked from the highest: 6 is 19th of 24
    finally:
        del style.TEAM_COLOURS["t5"]
        plt.close("all")
