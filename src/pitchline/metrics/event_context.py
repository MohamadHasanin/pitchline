"""Gold event context from 360 freeze frames: where the opponents stood around each event.

One row per event whose frame is usable: its actor stands at the event's location. StatsBomb
gives paired events (duel, foul won, dispossessed, ...) one shared frame from the other
player's side, so those, and the few others anchored elsewhere, are left out.

Every frame shows only the players the camera saw, and the off-ball players have no identity,
so counts are of visible opponents. Distances are in metres, in the acting team's frame
(attacking left to right, goal centre at (105, 34)); "goal side" is measured to the nearest
point of the goal.
"""

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from pitchline.schema import PITCH_LENGTH, PITCH_WIDTH

ACTOR_TOLERANCE = 2.0  # metres between the frame's actor and the event's location
GOAL = (PITCH_LENGTH, PITCH_WIDTH / 2)
POSTS = (PITCH_WIDTH / 2 - 3.66, PITCH_WIDTH / 2 + 3.66)  # a 7.32 m goal
DEFENSIVE_LINE = 4  # the opponents' deepest outfield players that make up their back line
NEAR_BALL = 15.0  # metres: the opponents close enough to the ball to defend it
OUTFIELD = 10  # a full outfield, needed to measure the opponents' length and width


class EventContextSchema(pa.DataFrameModel):
    """One row per event with a usable freeze frame."""

    game_id: Series[str]
    event_id: Series[str]
    teammates_visible: Series[int] = pa.Field(ge=0)  # not counting the actor
    opponents_visible: Series[int] = pa.Field(ge=0)
    nearest_opponent: Series[float] = pa.Field(ge=0, nullable=True)  # metres from the actor
    opponents_goal_side: Series[int] = pa.Field(ge=0)  # outfield, nearer the goal than the ball
    opponents_behind: Series[int] = pa.Field(ge=0)  # outfield, further from the goal than it
    opponents_bypassed: Series[float] = pa.Field(ge=0, nullable=True)  # events with an end only
    opponents_in_cone: Series[int] = pa.Field(ge=0)  # inside ball-to-posts triangle, keeper too
    keeper_x: Series[float] = pa.Field(nullable=True)  # the opponents' keeper, if visible
    keeper_y: Series[float] = pa.Field(nullable=True)
    defensive_line_x: Series[float] = pa.Field(nullable=True)  # mean x of their back line
    opponents_near_ball: Series[int] = pa.Field(ge=0)  # outfield, within NEAR_BALL metres
    # deepest to highest and widest apart outfield opponents, only when all 10 are visible
    opponents_length: Series[float] = pa.Field(ge=0, nullable=True)
    opponents_width: Series[float] = pa.Field(ge=0, nullable=True)

    class Config:
        strict = True
        coerce = True
        unique = ["game_id", "event_id"]


def to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    """Distance to the nearest point of the opponents' goal, between the posts (as Hudl
    StatsBomb's Players Bypassed measures goal side)."""
    return np.hypot(GOAL[0] - x, y - np.clip(y, *POSTS))


def in_cone(px, py, bx, by) -> pd.Series:
    """Whether (px, py) lies in the triangle from the ball (bx, by) to the two posts."""
    corners = [(bx, by), (GOAL[0], POSTS[0]), (GOAL[0], POSTS[1])]

    def side(a, b):  # which side of the edge a -> b the point is on
        return (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])

    s1, s2, s3 = (side(corners[i], corners[(i + 1) % 3]) for i in range(3))
    return ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))


def event_context(events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Context of each event (silver) from its freeze frame (silver), as EventContextSchema."""
    keys = ["match_id", "event_id"]
    where = ["x", "y", "end_x", "end_y"]
    start = events.drop_duplicates(keys)[[*keys, *where]]
    start = start.rename(columns={c: f"{c}_event" for c in where})
    f = frames.merge(start.astype({f"{c}_event": float for c in where}), on=keys)
    actor = f[f["actor"]]
    usable = actor.loc[
        np.hypot(actor["x"] - actor["x_event"], actor["y"] - actor["y_event"]) <= ACTOR_TOLERANCE,
        keys,
    ]
    f = f.merge(usable, on=keys)
    ball_x, ball_y = f["x_event"], f["y_event"]
    f["d_ball"] = np.hypot(f["x"] - ball_x, f["y"] - ball_y)
    f["d_goal"] = to_goal(f["x"], f["y"])
    start_goal, end_goal = to_goal(ball_x, ball_y), to_goal(f["end_x_event"], f["end_y_event"])
    opp = ~f["teammate"]
    outfield = opp & ~f["keeper"]
    f["goal_side"] = outfield & (f["d_goal"] < start_goal)
    f["behind"] = outfield & (f["d_goal"] > start_goal)
    # bypassed: between the ball and the goal at the start, behind the ball where it ended
    f["bypassed"] = (outfield & (f["d_goal"] < start_goal) & (f["d_goal"] > end_goal)).where(
        f["end_x_event"].notna()
    )
    f["in_cone"] = opp & in_cone(f["x"], f["y"], ball_x, ball_y)
    f["near_ball"] = outfield & (f["d_ball"] <= NEAR_BALL)
    f["opponent"] = opp
    f["opp_d_ball"] = f["d_ball"].where(opp)
    g = f.groupby(keys)
    table = pd.DataFrame(
        {
            "teammates_visible": g["teammate"].sum() - 1,  # the actor is a teammate
            "opponents_visible": g["opponent"].sum(),
            "nearest_opponent": g["opp_d_ball"].min(),
            "opponents_goal_side": g["goal_side"].sum(),
            "opponents_behind": g["behind"].sum(),
            "opponents_bypassed": g["bypassed"].sum(min_count=1),
            "opponents_in_cone": g["in_cone"].sum(),
            "opponents_near_ball": g["near_ball"].sum(),
        }
    )
    keeper = f[opp & f["keeper"]].groupby(keys)[["x", "y"]].first()
    table["keeper_x"], table["keeper_y"] = keeper["x"], keeper["y"]
    deepest = f[outfield].sort_values("x", ascending=False).groupby(keys).head(DEFENSIVE_LINE)
    line = deepest.groupby(keys)["x"].agg(["mean", "size"])
    table["defensive_line_x"] = line["mean"].where(line["size"] == DEFENSIVE_LINE)
    shape = (
        f[outfield]
        .groupby(keys)
        .agg(
            n=("x", "size"),
            x_min=("x", "min"),
            x_max=("x", "max"),
            y_min=("y", "min"),
            y_max=("y", "max"),
        )
    )
    full = shape["n"] == OUTFIELD
    table["opponents_length"] = (shape["x_max"] - shape["x_min"]).where(full)
    table["opponents_width"] = (shape["y_max"] - shape["y_min"]).where(full)
    table = table.reset_index().rename(columns={"match_id": "game_id"})
    return EventContextSchema.validate(table)
