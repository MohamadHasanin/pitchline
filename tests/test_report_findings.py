"""The findings engine on made-up distributions: which measures become findings, how they
read, and how to beat the team."""

import re
import string

import numpy as np
import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import engine, findings, profile

CAT = findings.CATALOGUE

TEAMS = [f"t{i:02d}" for i in range(24)]
PAGE_TITLES = {"In possession: build-up", "In possession: progression and losses",
               "Out of possession", "Chances", "Set pieces and game state"}  # fmt: skip


def pick(table: pd.DataFrame, team: str) -> list[engine.Finding]:
    """The team's headline findings, by the shared engine on the team catalogue."""
    return engine.select(CAT, engine.candidates(CAT, table, team))


def ladder(**overrides) -> pd.DataFrame:
    """24 teams, team i holding value i on every measure (t23 the highest everywhere), with
    columns replaced by `overrides` (key -> values in team order)."""
    table = pd.DataFrame({m.key: np.arange(24.0) for m in profile.MEASURES}, index=TEAMS)
    for key, values in overrides.items():
        table[key] = values
    return table


def test_every_measure_has_four_texts_with_only_known_fields():
    assert set(findings.TEXTS) == {m.key for m in profile.MEASURES}
    for key, texts in findings.TEXTS.items():
        assert len(texts) == 4, key
        for text in texts:
            fields = {f for _, f, _, _ in string.Formatter().parse(text) if f}
            assert fields <= {"team", "value", "rank"}, key


def test_every_measure_points_to_a_report_page():
    assert {findings.page_of(m.key) for m in profile.MEASURES} == PAGE_TITLES


def test_an_extreme_team_gets_five_findings_spread_and_not_repeated():
    chosen = pick(ladder(), "t23")
    assert len(chosen) == CAT.most
    assert all(f.percentile >= 0.75 and f.side == "high" for f in chosen)
    phases = pd.Series([f.group for f in chosen]).value_counts()
    assert phases.max() <= CAT.per_group
    assert not any(CAT.tell_same_story(a, b) for a in chosen for b in chosen if a is not b)


def test_a_middling_team_gets_no_findings():
    """Rank 12 of 24 is near the median on everything: nothing sets it apart."""
    assert pick(ladder(), "t12") == []


def test_the_bar_drops_to_a_third_when_fewer_than_three_pass_a_quarter():
    middle = np.r_[np.arange(12.0), 99.0, np.arange(12.0, 23.0)]  # t12 tops two measures,
    near = np.r_[np.arange(12.0), 16.5, np.arange(12.0, 23.0)]  # and is 17th on one
    table = ladder(npxg=middle, xg_against=middle, ppda=near)
    keys = {f.key for f in pick(table, "t12")}
    assert {"npxg", "xg_against", "ppda"} <= keys


def test_text_states_the_value_and_the_rank():
    chosen = engine.candidates(CAT, ladder(), "t23")
    ppda = next(f for f in chosen if f.key == "ppda")
    assert "23.0 opponent passes" in ppda.headline and "the highest of 24" in ppda.headline
    assert ppda.weakness  # lower PPDA is better: the highest is the weakest press
    assert not next(f for f in chosen if f.key == "npxg").weakness
    assert not next(f for f in chosen if f.key == "possession_share").weakness  # style


def test_rank_text_counts_only_teams_with_a_value():
    values = pd.Series([1.0, 2.0, np.nan, 4.0], index=["a", "b", "c", "d"])
    assert engine.rank_text(values, "d", "high") == "the highest of 3"
    assert engine.rank_text(values, "b", "low") == "2nd lowest of 3"


def test_how_to_beat_starts_with_how_they_defend():
    """t00 is the lowest everywhere: its weaknesses are low quality measures (and high
    lower-is-better ones are its strengths); how it defends comes first."""
    beat = findings.how_to_beat(engine.candidates(CAT, ladder(), "t00"))
    assert len(beat) == findings.HOW_TO_BEAT
    out_of_possession = {findings.TEXTS[m.key][3] for m in profile.MEASURES
                         if m.group == profile.OUT_POSS and m.better}  # fmt: skip
    assert beat[0] in out_of_possession
    assert not any(re.search(r"\{\w+\}", b) for b in beat)


@pytest.mark.parametrize("percentile, verdict", [(0.77, "high"), (0.75, "high"),
                                                 (0.74, "median"), (0.5, "median"),
                                                 (0.26, "median"), (0.25, "low"),
                                                 (0.02, "low")])  # fmt: skip
def test_verdict_bands(percentile, verdict):
    assert engine.verdict(percentile) == verdict


def test_labels_read_inside_a_sentence():
    assert engine.lower("Possession share") == "possession share"
    assert engine.lower("PPDA (opponent passes)") == "PPDA (opponent passes)"
    assert engine.lower("xG conceded per match") == "xG conceded per match"


def test_full_profile_covers_every_measure_in_catalogue_order():
    rows = findings.full_profile(ladder(), "t05")
    assert [f.key for f in rows] == [m.key for m in profile.MEASURES]
    missing = ladder(npxg=[np.nan] + list(range(23)))  # no value: no row
    assert "npxg" not in {f.key for f in findings.full_profile(missing, "t00")}


def test_near_the_median_the_profile_says_so_and_asks_for_no_plan():
    rows = findings.full_profile(ladder(), "t12")
    assert {f.verdict for f in rows} == {"median"}
    npxg = next(f for f in rows if f.key == "npxg")
    assert npxg.text == "t12 are close to the median on non-penalty xG per match: 12.00, " \
                        "12th highest of 24."  # fmt: skip
    assert npxg.advice == CAT.median_advice


def test_at_the_extremes_the_profile_uses_the_headline_and_implication():
    rows = findings.full_profile(ladder(), "t23")
    assert {f.verdict for f in rows} == {"high"}
    assert all(f.text == f.headline and f.advice == f.implication for f in rows)


@pytest.mark.skipif(not (GOLD_DIR / "team_match.parquet").exists(), reason="no gold tables")
def test_every_real_team_gets_findings_and_ways_to_beat_it():
    table = profile.profile()
    for team in table.index:
        chosen, beat = findings.findings(table, team)
        assert CAT.fewest <= len(chosen) <= CAT.most, team
        assert len(beat) == findings.HOW_TO_BEAT, team
        assert all(team in f.headline and "{" not in f.headline for f in chosen)
        assert len(findings.full_profile(table, team)) == table.loc[team].notna().sum()
