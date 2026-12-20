"""Scouting findings: texts for every metric, strengths and weaknesses on the right side,
summaries that read right, and the three lists of the scouting report."""

import string

import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import engine, player_findings, players, positions, templates


def test_every_metric_has_four_texts_with_known_fields():
    assert set(player_findings.TEXTS) == set(templates.METRICS)
    for key, texts in player_findings.TEXTS.items():
        assert len(texts) == 4, key
        for text in texts:
            fields = {f for _, f, _, _ in string.Formatter().parse(text) if f}
            assert fields <= {"player", "value", "rank", "pool"}, key
    assert set().union(*player_findings.RELATED) <= set(templates.METRICS)


def test_each_family_catalogue_is_its_template_ranked_in_its_pool():
    for family in positions.FAMILIES:
        cat = player_findings.catalogue(family)
        assert [m.key for m in cat.measures] == templates.TEMPLATES[family]
        assert cat.fill == {"pool": player_findings.POOLS[family]}


def test_traits_read_the_right_way_round():
    cat = player_findings.catalogue(positions.CM)
    losses = engine.Finding(
        subject="x", key="ball_losses_p90", group="passing", value=0.2, percentile=0.02,
        side="low", rank="", headline="", implication="", weakness=False, verdict="low",
        label="Ball losses", shown="0.20", text="", advice="",
    )  # fmt: skip
    assert player_findings.trait(losses, cat, good=True) == "few ball losses"
    assert player_findings.trait(losses, cat, good=False) == "too many ball losses"


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "player_totals.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def profiled():
    return players.build()


def test_every_player_gets_a_full_read(profiled):
    for name, row in profiled.table.iterrows():
        read = player_findings.scout(profiled, name)
        cat = player_findings.catalogue(row["family"])
        assert len(read.full_profile) == profiled.pools[row["family"]].loc[name].notna().sum()
        assert len(read.strengths) <= 3 and len(read.weaknesses) <= 2
        for f in read.strengths:
            assert player_findings.quality_side(f, cat) >= 0.75, name
        for f in read.weaknesses:
            assert player_findings.quality_side(f, cat) <= 0.25, name
        texts = [read.role, read.summary, *(f.text for f in read.full_profile)]
        assert not any("{" in t for t in texts), name
        assert read.role.startswith(f"Profile: {row['profile'].lower()}")


def test_most_significant_are_each_familys_top_five_ranked_players(profiled):
    top = player_findings.most_significant(profiled)
    assert top["ranked"].all()
    assert (top.groupby("family").size() == player_findings.TOP).all()
    for family, rows in top.groupby("family"):
        ranked = profiled.table[(profiled.table["family"] == family) & profiled.table["ranked"]]
        assert set(rows.index) == set(ranked.nlargest(player_findings.TOP, "overall").index)


def test_ones_to_watch_and_breakouts_follow_their_rules(profiled):
    semis = player_findings.semi_finalists()
    assert semis == {"Spain", "England", "France", "Netherlands"}
    watch = player_findings.ones_to_watch(profiled)
    assert watch["ranked"].all() and not watch["team"].isin(semis).any()
    assert (watch["family_rank"] > 1 - player_findings.WATCH_TOP).all()
    new = player_findings.breakouts(profiled)
    assert new["minutes"].between(*player_findings.BREAKOUT_MINUTES).all()
    assert (new["family_rank"] > 1 - player_findings.BREAKOUT_TOP).all()
    assert not set(new.index) & set(watch.index)  # two distinct lists
    assert isinstance(new, pd.DataFrame) and new["overall"].is_monotonic_decreasing
