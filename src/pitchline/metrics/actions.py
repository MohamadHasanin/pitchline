"""Gold layer: SPADL actions of every match with their xT and VAEP values, in one table."""

from pathlib import Path

import pandas as pd

from pitchline.adapters.statsbomb import SILVER_DIR
from pitchline.metrics.spadl import to_actions
from pitchline.metrics.vaep import features, labels, probabilities, values
from pitchline.metrics.xt import xt

GOLD_FILE = Path("data/gold/actions.parquet")


def build() -> pd.DataFrame:
    """SPADL actions of all silver matches, plus xt, P(scores)/P(concedes) and VAEP values.

    VAEP needs models trained across matches, so all matches are valued together. Shootout
    actions (period 5) get no VAEP columns (missing); their xT is 0, as for any shot.
    """
    actions = pd.concat(
        [to_actions(pd.read_parquet(f)) for f in sorted(SILVER_DIR.glob("*.parquet"))],
        ignore_index=True,
    )
    actions["xt"] = xt(actions)
    play = actions[actions["period_id"] < 5]
    p = probabilities(features(play), labels(play), play["game_id"])
    vaep = values(play, p).join(p.add_prefix("p_"))  # p_scores, p_concedes
    return actions.join(vaep)  # shootout rows have no match in `vaep`, so they stay missing


def write() -> Path:
    """Build the gold actions table and write it as Parquet."""
    actions = build()
    GOLD_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = GOLD_FILE.with_suffix(".tmp")
    actions.to_parquet(tmp, index=False)
    tmp.replace(GOLD_FILE)  # atomic, as in the silver layer
    return GOLD_FILE


if __name__ == "__main__":
    print(write())
