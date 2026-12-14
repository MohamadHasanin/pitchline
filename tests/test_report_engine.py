"""The shared findings engine is not tied to teams: on a made-up catalogue of players it
fills the texts with the player's name, ranks within the pool, and caps per group."""

import numpy as np
import pandas as pd

from pitchline.reports import engine

MEASURES = [
    engine.Measure("passes", "Passes per 90", "passing", "{:.0f}", True),
    engine.Measure("long_balls", "Long balls per 90", "passing", "{:.1f}", None),
    engine.Measure("tackles", "Tackles per 90", "defending", "{:.1f}", True),
    engine.Measure("fouls", "Fouls per 90", "defending", "{:.1f}", False),
]
CATALOGUE = engine.Catalogue(
    measures=MEASURES,
    texts={
        m.key: (
            f"{{player}} high on {m.key}: {{value}}, {{rank}}.",
            f"do {m.key}",
            f"{{player}} low on {m.key}: {{value}}, {{rank}}.",
            f"undo {m.key}",
        )
        for m in MEASURES
    },  # fmt: skip
    name_field="player",
    median_text="{player} is close to the median on {label}: {value}, {rank}.",
    median_advice="Nothing to note.",
    per_group=1,
    most=2,
    fewest=1,
)
POOL = pd.DataFrame({m.key: np.arange(10.0) for m in MEASURES},
                    index=[f"Player {i}" for i in range(10)])  # fmt: skip


def test_texts_name_the_player_and_rank_within_the_pool():
    rows = engine.full_profile(CATALOGUE, POOL, "Player 9")
    assert [r.key for r in rows] == [m.key for m in MEASURES]
    assert rows[0].text == "Player 9 high on passes: 9, the highest of 10."
    assert rows[3].weakness  # fouls: lower is better
    middle = engine.full_profile(CATALOGUE, POOL, "Player 5")[0]
    assert middle.text == "Player 5 is close to the median on passes per 90: 5, 5th highest of 10."
    assert middle.advice == "Nothing to note."


def test_headline_findings_respect_the_catalogue_caps():
    chosen = engine.select(CATALOGUE, engine.candidates(CATALOGUE, POOL, "Player 0"))
    assert len(chosen) == CATALOGUE.most
    assert len({f.group for f in chosen}) == len(chosen)  # one per group


def test_oriented_percentiles_turn_lower_is_better_around():
    pct = engine.oriented_percentiles(POOL, "Player 9", MEASURES)
    assert pct["passes"] == 95 and pct["fouls"] == 5  # most fouls: the worst
