"""The README's headline findings quote the data: these checks fail when they go stale."""

from pathlib import Path

import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import data, player_findings, players, profile, tournament

README = Path(__file__).parents[1] / "README.md"


def test_rank_correlation_is_spearmans():
    table = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 40.0, 30.0]})
    assert tournament.rank_correlation(table, "a", "b") == pytest.approx(0.8)  # 1 - 6*2/60


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def section():
    text = README.read_text()
    return text[text.index("## Headline findings") : text.index("## Quick start")]


def test_tournament_findings(section):
    tm = data.gold("team_match")
    sources = tournament.xg_sources(tm)
    total = sources.sum()
    assert f"Of the tournament's {total:.1f} xG" in section
    for source in ("set piece", "penalty", "open play"):
        assert f"{sources[source]:.1f} ({sources[source] / total:.0%})" in section, source
    table = tournament.pressing(tm)
    assert f"is {tournament.rank_correlation(table, 'ppda', 'conceded'):.2f}" in section
    assert f"({tournament.rank_correlation(table, 'ppda', 'xg_against'):.2f} with xG" in section
    finishing = tournament.finishing()
    assert finishing.idxmax() == "Spain" and f"Spain scored {finishing['Spain']:.1f}" in section
    for team in ("France", "Portugal"):
        assert f"{team} scored {-finishing[team]:.1f} fewer" in section or (
            f"{team} {-finishing[team]:.1f} fewer" in section
        )
    assert list(finishing.index[:2]) == ["France", "Portugal"]  # the two biggest shortfalls


def test_finalists_and_scouting(section):
    table = profile.profile()
    assert f"({table.loc['Spain', 'high_turnovers']:.1f} high turnovers" in section
    assert f"turned {table.loc['Spain', 'possessions_to_shot']:.1%} of possessions" in section
    assert f"({table.loc['England', 'between_lines_share']:.1%} of receptions" in section
    profiled = players.build()
    best = player_findings.most_significant(profiled, n=1)["overall"]
    assert best.idxmax() == "Aymeric Laporte" and f"({best.max():.0f}, a carrying" in section
    assert f"of the {len(profiled.table)} players" in section
    assert player_findings.ones_to_watch(profiled).index[0] == "Mykola Matvienko"
