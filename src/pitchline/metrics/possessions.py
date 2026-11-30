"""Possession chains: one row per possession, describing the spell of play of the team in control.

A possession is the provider's (see EventSchema); it lists every event in the match, so
possessions with no SPADL action (e.g. only a ball receipt) are kept, with n_actions = 0.
Figures come from the possession team's own actions; the other team's actions during it
(tackles, clearances, ...) still carry its possession_id and only show up as interruptions.
`actions` are gold actions: SPADL plus their xt and vaep_value.
"""

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from pitchline.metrics.spadl import ACTION_TYPES, fill_possessions
from pitchline.metrics.vaep import SHOTS, goals
from pitchline.metrics.xt import zone

KEYS = ["game_id", "possession_id"]

# StatsBomb starts a new possession at every restart, even for the same team, so the next
# possession's first action tells how this one ended
FOUL_RESTARTS = ("freekick_short", "freekick_crossed", "shot_freekick", "shot_penalty")
OUT_RESTARTS = ("throw_in", "goalkick", "corner_crossed", "corner_short")
END_TYPES = ("goal", "shot", "offside", "period_end", "foul", "out_of_play", "retained", "turnover")
ZONES = 96  # the 12 x 8 xT grid


class PossessionSchema(pa.DataFrameModel):
    """One row per possession; figures are missing when the team has no own actions in it."""

    game_id: Series[str]
    possession_id: Series[int] = pa.Field(ge=1)
    team_id: Series[str]  # the possession team
    period_id: Series[int] = pa.Field(ge=1, le=5)  # the period it starts in
    start_time: Series[float] = pa.Field(ge=0, nullable=True)  # seconds into the period
    end_time: Series[float] = pa.Field(ge=0, nullable=True)
    duration: Series[float] = pa.Field(ge=0, nullable=True)
    n_actions: Series[int] = pa.Field(ge=0)
    last_action_type: Series[str] = pa.Field(isin=ACTION_TYPES, nullable=True)
    end_type: Series[str] = pa.Field(isin=END_TYPES, nullable=True)
    start_zone: Series[pd.Int64Dtype] = pa.Field(ge=0, lt=ZONES, nullable=True)
    n_interruptions: Series[int] = pa.Field(ge=0)
    xt: Series[float] = pa.Field(nullable=True)  # sum over the team's own actions
    vaep: Series[float] = pa.Field(nullable=True)  # same; missing in the shootout

    class Config:
        strict = True
        coerce = True
        unique = ["game_id", "possession_id"]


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
        first_action_type=("type_name", "first"),
        last_action_type=("type_name", "last"),
        last_result=("result_name", "last"),
        xt=("xt", "sum"),
    )
    # min_count=1: missing, not 0, when every value is missing (shootout actions have no VAEP)
    stats["vaep"] = own.groupby(KEYS)["vaep_value"].sum(min_count=1).to_numpy()
    # where the possession team's first action starts, as an xT grid zone (0-95)
    stats["start_zone"] = zone(stats.pop("start_x"), stats.pop("start_y"))
    stats = stats.merge(interruptions(actions), on=KEYS, how="left")
    stats = stats.merge(scoring(actions), on=KEYS, how="left")
    chains = possessions.merge(stats, on=KEYS, how="left", validate="one_to_one")
    chains["duration"] = chains["end_time"] - chains["start_time"]  # within one period
    chains["start_zone"] = chains["start_zone"].astype("Int64")  # missing with no own actions
    for col in ("n_actions", "n_interruptions"):
        chains[col] = chains[col].fillna(0).astype(int)
    chains["end_type"] = end_types(chains)
    columns = list(PossessionSchema.to_schema().columns)  # in the schema's order, no helpers
    return PossessionSchema.validate(chains[columns])


def scoring(actions: pd.DataFrame) -> pd.DataFrame:
    """Per possession: did the possession team score, concede or shoot during it?"""
    own = actions["team_id"] == actions["possession_team_id"]
    goal, own_goal = goals(actions)  # an own goal counts for the other team
    flags = pd.DataFrame(
        {
            "scored": (goal & own) | (own_goal & ~own),
            "conceded": (goal & ~own) | (own_goal & own),
            "shot": actions["type_name"].isin(SHOTS) & own,
        }
    )
    return flags.groupby([actions["game_id"], actions["possession_id"]]).any().reset_index()


def end_types(chains: pd.DataFrame) -> pd.Series:
    """How each possession with own actions ended (missing for the others), first match wins:

    goal (scored), turnover (the opponent won the ball and scored within it), shot, offside,
    period_end (no later possession in the period), foul (next starts with a free kick or
    penalty), out_of_play (throw-in, goal kick or corner), retained (the same team carries on in
    open play, e.g. a keeper's save it holds, or a drop ball), turnover (anything else).
    """
    played = chains[chains["n_actions"] > 0]
    nxt = played.groupby("game_id")[["team_id", "period_id", "first_action_type"]].shift(-1)
    rules = {
        "goal": played["scored"],
        "turnover": played["conceded"],
        "shot": played["shot"],
        "offside": played["last_result"] == "offside",
        "period_end": nxt["period_id"] != played["period_id"],  # also missing = last of game
        "foul": nxt["first_action_type"].isin(FOUL_RESTARTS),
        "out_of_play": nxt["first_action_type"].isin(OUT_RESTARTS),
        "retained": nxt["team_id"] == played["team_id"],
    }
    flags = [cond.fillna(False).astype(bool) for cond in rules.values()]
    ends = np.select(flags, list(rules), default="turnover")
    return pd.Series(ends, index=played.index).reindex(chains.index)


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
