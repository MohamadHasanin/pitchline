"""Possession chains: one row per possession, describing the spell of play of the team in control.

A possession is the provider's (see EventSchema); it lists every event in the match, so
possessions with no SPADL action (e.g. only a ball receipt) are kept, with n_actions = 0.
Figures come from the possession team's own actions; the other team's actions during it
(tackles, clearances, ...) still carry its possession_id and only show up as interruptions.
"""

import pandas as pd

from pitchline.metrics.spadl import fill_possessions
from pitchline.metrics.xt import zone

KEYS = ["game_id", "possession_id"]


def chains(events: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """One row per possession of the matches in `events` (silver) and `actions` (SPADL)."""
    events = pd.concat(fill_possessions(match) for _, match in events.groupby("match_id"))
    # every possession, with its team and the period it starts in; a few run on into the
    # next period through half-time events only (half end, substitutions), never actions
    possessions = (
        events.rename(columns={"match_id": "game_id"})
        .groupby(KEYS, as_index=False)
        .agg(team_id=("possession_team_id", "first"), period_id=("period", "first"))
    )
    actions = actions.sort_values(["game_id", "action_id"])
    own = actions[actions["team_id"] == actions["possession_team_id"]]
    stats = own.groupby(KEYS, as_index=False).agg(
        start_time=("time_seconds", "first"),
        end_time=("time_seconds", "last"),
        n_actions=("action_id", "size"),
        start_x=("start_x", "first"),
        start_y=("start_y", "first"),
        last_action_type=("type_name", "last"),
    )
    # where the possession team's first action starts, as an xT grid zone (0-95)
    stats["start_zone"] = zone(stats.pop("start_x"), stats.pop("start_y"))
    stats = stats.merge(interruptions(actions), on=KEYS, how="left")
    chains = possessions.merge(stats, on=KEYS, how="left", validate="one_to_one")
    chains.insert(6, "duration", chains["end_time"] - chains["start_time"])  # within one period
    chains["start_zone"] = chains["start_zone"].astype("Int64")  # missing with no own actions
    for col in ("n_actions", "n_interruptions"):
        chains[col] = chains[col].fillna(0).astype(int)
    return chains


def interruptions(actions: pd.DataFrame) -> pd.DataFrame:
    """Per possession, how many times the other team touched the ball between the possession
    team's first and last action (e.g. a clearance it won back); a run of consecutive touches
    by the other team counts once. Touches after the team's last action end the possession,
    so they aren't interruptions. `actions` must be in order (game_id, action_id)."""
    own = actions["team_id"] == actions["possession_team_id"]
    keys = [actions["game_id"], actions["possession_id"]]
    after_first = own.groupby(keys).cummax()
    before_last = own.iloc[::-1].groupby(keys).cummax().reindex(own.index)  # back in order
    middle = ~own & after_first & before_last
    starts = middle & ~middle.groupby(keys).shift(1, fill_value=False)  # first touch of a run
    counts = starts.groupby(keys).sum().rename("n_interruptions")
    return counts.rename_axis(KEYS).reset_index()
