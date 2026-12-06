"""Gold layer: SPADL actions of every match with their xT and VAEP values, the possession
chains built from them, the extra events that aren't SPADL actions, and each event's context
from its 360 freeze frame, as four tables."""

from pathlib import Path

import pandas as pd

from pitchline.adapters.statsbomb import FRAMES_DIR, SILVER_DIR
from pitchline.metrics.event_context import event_context
from pitchline.metrics.events_extra import extra_events
from pitchline.metrics.possessions import chains
from pitchline.metrics.spadl import to_actions
from pitchline.metrics.vaep import features, labels, probabilities, values
from pitchline.metrics.xt import xt

ACTIONS_FILE = Path("data/gold/actions.parquet")
POSSESSIONS_FILE = Path("data/gold/possessions.parquet")
EVENTS_EXTRA_FILE = Path("data/gold/events_extra.parquet")
EVENT_CONTEXT_FILE = Path("data/gold/event_context.parquet")


def build() -> tuple[pd.DataFrame, ...]:
    """(actions, possessions, extra events, event context) of all silver matches.

    Actions are SPADL plus xt, P(scores)/P(concedes) and VAEP values. VAEP needs models trained
    across matches, so all matches are valued together. Shootout actions (period 5) get no VAEP
    columns (missing); their xT is 0, as for any shot.
    """
    events = pd.concat(
        [pd.read_parquet(f) for f in sorted(SILVER_DIR.glob("*.parquet"))], ignore_index=True
    )
    actions = pd.concat(
        [to_actions(match) for _, match in events.groupby("match_id")], ignore_index=True
    )
    actions["xt"] = xt(actions)
    play = actions[actions["period_id"] < 5]
    p = probabilities(features(play), labels(play), play["game_id"])
    vaep = values(play, p).join(p.add_prefix("p_"))  # p_scores, p_concedes
    actions = actions.join(vaep)  # shootout rows have no match in `vaep`, so they stay missing
    frames = pd.concat(
        [pd.read_parquet(f) for f in sorted(FRAMES_DIR.glob("*.parquet"))], ignore_index=True
    )
    return actions, chains(events, actions), extra_events(events), event_context(events, frames)


def save(table: pd.DataFrame, path: Path) -> Path:
    """Write a table as Parquet, atomically as in the silver layer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def write() -> list[Path]:
    """Build the gold tables and write them."""
    actions, possessions, extra, context = build()
    return [
        save(actions, ACTIONS_FILE),
        save(possessions, POSSESSIONS_FILE),
        save(extra, EVENTS_EXTRA_FILE),
        save(context, EVENT_CONTEXT_FILE),
    ]


if __name__ == "__main__":
    print(*write(), sep="\n")
