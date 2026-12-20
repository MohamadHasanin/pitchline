"""Positions, families, templates and roles: every position has a family, every template
metric exists, and every role is built from its family's template."""

import pandas as pd
import pytest

from pitchline.adapters.statsbomb import LINEUPS_DIR
from pitchline.gold.run import GOLD_DIR
from pitchline.reports import positions, templates


def test_primary_position_is_the_one_with_most_minutes():
    played = pd.DataFrame(
        {"player_id": ["a", "a", "a", "b", "b"],
         "position": ["Left Back", "Left Wing", "Left Back", "Striker", "Right Wing"],
         "minutes": [90.0, 120.0, 45.0, 60.0, 60.0]}
    )  # fmt: skip
    table = positions.primary_positions(played)
    assert table.loc["a", ["position", "family"]].tolist() == ["Left Back", "Full-back"]
    assert table.loc["a", "share"] == pytest.approx(135 / 255)
    assert table.loc["b", "position"] == "Right Wing"  # a tie: alphabetical, every run


def test_every_template_metric_is_defined_and_every_role_uses_its_template():
    for family in positions.FAMILIES:
        keys = templates.TEMPLATES[family]
        assert len(keys) == len(set(keys)) and set(keys) <= set(templates.METRICS), family
        family_roles = templates.roles(family)
        assert 2 <= len(family_roles) <= 4, family
        for role in family_roles:
            assert set(role.weights) <= set(keys), role.name
            assert set(role.weights.values()) <= {1, 2, 3}, role.name
    names = [r.name for r in templates.ROLES]
    assert len(names) == len(set(names))
    assert {m.group for f in positions.FAMILIES for m in templates.measures(f)} <= set(
        templates.SKILLS
    )


def test_npxg_per_shot_needs_a_shot():
    table = pd.DataFrame({"npxg": [0.6, 0.0], "shots": [4, 0]})
    assert templates.per_shot(table).tolist()[0] == pytest.approx(0.15)
    assert pd.isna(templates.per_shot(table).iloc[1])


@pytest.mark.skipif(not LINEUPS_DIR.exists(), reason="no silver data")
def test_every_position_in_the_lineups_has_a_family():
    played = set(pd.read_parquet(LINEUPS_DIR, columns=["position"])["position"])
    assert played <= set(positions.FAMILY_OF)


@pytest.mark.skipif(not (GOLD_DIR / "player_totals.parquet").exists(), reason="no gold")
def test_every_metric_is_a_player_totals_column_or_derived_from_them():
    columns = set(pd.read_parquet(GOLD_DIR / "player_totals.parquet").columns)
    for key in templates.METRICS:
        assert key in columns or key in templates.DERIVED, key
