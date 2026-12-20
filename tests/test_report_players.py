"""Player profiles: rates need attempts, role fits are weighted percentiles, every ranked
player has one family and profile, and similar players share his family."""

import numpy as np
import pandas as pd
import pytest

from pitchline.gold.run import GOLD_DIR
from pitchline.reports import engine, players, positions, templates


def test_rates_on_too_few_attempts_are_left_missing():
    totals = pd.DataFrame(
        {"take_ons": [4, 5], "take_on_success": [1.0, 0.6], "saves": [3, 3],
         "goals_conceded": [1, 2], "save_pct": [0.75, 0.6], "aerials_won": [2, 3],
         "aerials_lost": [2, 2], "aerial_win_rate": [0.5, 0.6], "long_balls": [9, 1],
         "long_ball_completion": [0.5, 1.0], "shots": [2, 6], "npxg": [0.4, 0.9], "npg": [1, 1],
         "dispossessed_p90": [1.0, 0.5], "bad_touches_p90": [0.5, 0.5], "claims_p90": [0.0, 0.0],
         "punches_p90": [0.0, 0.0]}
    )  # fmt: skip
    t = players.metrics(totals)
    assert pd.isna(t.loc[0, "take_on_success"]) and t.loc[1, "take_on_success"] == 0.6
    assert pd.isna(t.loc[0, "save_pct"]) and t.loc[1, "save_pct"] == 0.6  # 4 vs 5 shots faced
    assert pd.isna(t.loc[1, "long_ball_completion"])  # one long ball
    assert pd.isna(t.loc[0, "npxg_per_shot"])  # two shots
    assert t.loc[1, "npxg_per_shot"] == pytest.approx(0.15)
    assert t["ball_losses_p90"].tolist() == [1.5, 1.0]


def test_role_fit_is_the_weighted_average_of_the_percentiles_it_has():
    role = templates.roles(positions.CM)[0]  # deep-lying playmaker
    template = templates.TEMPLATES[positions.CM]  # every role of the family is scored
    pct = pd.DataFrame({key: [80.0, 80.0] for key in template}, index=["a", "b"])
    first = next(iter(role.weights))
    pct.loc["a", first] = 20.0
    pct.loc["b", first] = np.nan  # missing: the other metrics carry the weight
    fits = players.role_fits(pct, positions.CM)[role.name]
    total = sum(role.weights.values())
    weight = role.weights[first]
    assert fits["a"] == pytest.approx((20 * weight + 80 * (total - weight)) / total)
    assert fits["b"] == pytest.approx(80.0)


pytestmark = pytest.mark.skipif(not (GOLD_DIR / "player_totals.parquet").exists(),
                                reason="no gold tables")  # fmt: skip


@pytest.fixture(scope="module")
def profiled():
    return players.build()


def test_every_player_has_one_family_a_profile_and_a_score(profiled):
    t = profiled.table
    totals = pd.read_parquet(GOLD_DIR / "player_totals.parquet")
    assert len(t) == len(totals) and t.index.is_unique
    assert set(t["family"]) == set(positions.FAMILIES)
    assert (t["ranked"] == (t["minutes"] >= players.MIN_RANKED)).all()
    assert t["overall"].between(0, 100).all()
    for name, row in t.iterrows():
        names = [r.name for r in templates.roles(row["family"])]
        assert row["profile"] in names and row["profile_fit"] == row[names].max(), name


def test_pools_hold_their_family_on_its_template(profiled):
    for family, pool in profiled.pools.items():
        assert list(pool.columns) == templates.TEMPLATES[family]
        assert set(pool.index) == set(profiled.table.index[profiled.table["family"] == family])
        pct = profiled.percentiles[family]
        assert pct.stack().dropna().between(0, 100).all()  # missing: too few attempts
        oriented = engine.oriented(pool, templates.measures(family)) * 100
        pd.testing.assert_frame_equal(pct, oriented)


def test_similar_players_share_the_family_and_are_most_alike_first(profiled):
    sims = players.similar(profiled, "Toni Kroos")
    family = profiled.table.loc["Toni Kroos", "family"]
    assert len(sims) == players.SIMILAR and "Toni Kroos" not in sims.index
    assert (profiled.table.loc[sims.index, "family"] == family).all()
    assert sims.is_monotonic_decreasing and sims.between(-1, 1).all()
