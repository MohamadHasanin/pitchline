"""The README's Scouting section quotes the data: these checks fail when it goes stale."""

from pathlib import Path

import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import player_findings, players, positions, scouting_pages

README = Path(__file__).parents[1] / "README.md"

pytestmark = pytest.mark.skipif(not (GOLD_DIR / "player_totals.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def section():
    text = README.read_text()
    return text[text.index("## Scouting") : text.index("## Validation")]


@pytest.fixture(scope="module")
def profiled():
    return players.build()


def test_counts(section, profiled):
    t = profiled.table
    assert f"({len(t)} of them)" in section and f"{int(t['ranked'].sum())} with 270+" in section
    for family in positions.FAMILIES:
        assert f"{family.lower()} ({(t['family'] == family).sum()}" in section, family
    short = scouting_pages.shortlist(profiled)
    pages = 2 + len(scouting_pages.SIGNIFICANT_PAGES) + 2 + 4 * len(short)
    assert f"{pages} pages" in section and f"a shortlist of {len(short)}" in section
    assert f"**Ones to watch** ({len(player_findings.ones_to_watch(profiled))})" in section
    assert f"**breakouts** ({len(player_findings.breakouts(profiled))})" in section


def test_names_and_profiles(section, profiled):
    for name, row in player_findings.most_significant(profiled, n=1).iterrows():
        assert f"{name} ({row['team']}, {row['profile'].lower()}" in section, name
    t = profiled.table
    for name, fit in (("Toni Kroos", "(fit 87)"), ("Kylian Mbappé", "(92)"),
                      ("Lamine Yamal", "(80)")):  # fmt: skip
        assert f"{name} " in section and f"{t.loc[name, 'profile'].lower()} {fit}" in section
        assert round(t.loc[name, "profile_fit"]) == int("".join(c for c in fit if c.isdigit()))
    assert players.similar(profiled, "Toni Kroos").index[0] == "Granit Xhaka"
    assert players.similar(profiled, "Lamine Yamal").index[0] == "Nico Williams"
