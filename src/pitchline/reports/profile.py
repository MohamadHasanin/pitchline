"""The team profile: 54 measures for each of the 24 teams over the whole tournament, the
catalogue the opposition report draws its findings from, and each team's place on each.

Every measure is read or aggregated from the gold tables (no new gold metrics), over all of a
team's matches without the shootout, as a tournament total or rate rather than an average of
match rates, unless it says "per match". Locations are in the acting team's frame (attacking
left to right, goal centre at (105, 34)), and the zone rules are those of the gold SQL:
final third x >= 70, box x >= 88.5 and 13.84 <= y <= 54.16, long ball 32 m or more,
progressive 25% closer to the goal centre.
"""

import json

import numpy as np
import pandas as pd

from pitchline.reports import data
from pitchline.reports.engine import Measure

# zones and rules as in the gold SQL (passes.sql, team_match.sql)
FINAL_THIRD = 70.0
BOX_X, BOX_Y = 88.5, (13.84, 54.16)
CENTRAL_BOX_Y = (24.84, 43.16)  # the width of the six-yard box
CENTRE_CHANNEL = (68 / 3, 2 * 68 / 3)  # the middle third of the pitch's width
OWN_THIRD = 35.0
POSTS_Y = (34 - 3.66, 34 + 3.66)
LONG_BALL = 32.0
QUICK = 15.0  # seconds: a shot this soon after a restart or a regain comes from it
LATE = 30 * 60  # seconds into the second half: minute 75
MIN_STATE = 45.0  # minutes trailing needed to judge how a team chases a game: half a match
PASSES = ("pass", "cross", "throw_in", "freekick_short", "freekick_crossed", "corner_short",
          "corner_crossed", "goalkick")  # fmt: skip
OPEN_PLAY_PASSES = ("pass", "cross")
RESTARTS = ("throw_in", "freekick_short", "freekick_crossed", "corner_short", "corner_crossed",
            "goalkick", "shot_freekick", "shot_penalty")  # fmt: skip


PHASES = ("in possession", "out of possession", "chances created", "chances conceded",
          "set pieces", "game state")  # fmt: skip
IN_POSS, OUT_POSS, CREATED, CONCEDED, SET_PIECES, STATE = PHASES
MEASURES = [
    # in possession
    Measure("possession_share", "Possession share", IN_POSS, "{:.0%}", None),
    Measure("pass_completion", "Pass completion", IN_POSS, "{:.0%}", True),
    Measure("long_ball_share", "Long-ball share of open-play passes", IN_POSS, "{:.0%}", None),
    Measure("goal_kicks_short", "Goal kicks played short", IN_POSS, "{:.0%}", None),
    Measure(
        "progressive_passes_per_poss", "Progressive passes per possession", IN_POSS, "{:.2f}", True
    ),  # fmt: skip
    Measure(
        "progressive_carries_per_poss",
        "Progressive carries per possession",
        IN_POSS,
        "{:.2f}",
        True,
    ),  # fmt: skip
    Measure("central_progression", "Progression through the centre", IN_POSS, "{:.0%}", None),
    Measure("field_tilt", "Field tilt", IN_POSS, "{:.0%}", True),
    Measure("xt_per_poss", "Threat (xT) per possession", IN_POSS, "{:.3f}", True),
    Measure("bypassed_per_pass", "Opponents bypassed per pass", IN_POSS, "{:.2f}", True),
    Measure("bypassed_per_carry", "Opponents bypassed per carry", IN_POSS, "{:.2f}", True),
    Measure("line_breaking_share", "Line-breaking passes", IN_POSS, "{:.1%}", True),
    Measure("between_lines_share", "Receptions between the lines", IN_POSS, "{:.1%}", True),
    Measure("under_pressure_share", "Receptions under pressure", IN_POSS, "{:.0%}", None),
    Measure("back_pass_share", "Back passes in open play", IN_POSS, "{:.0%}", None),
    Measure(
        "high_press_completion_gap",
        "Build-up completion against a high line vs others",
        IN_POSS,
        "{:+.1%}",
        True,
    ),  # fmt: skip
    Measure("losses_own_third", "Ball losses in their own third", IN_POSS, "{:.0%}", False),
    Measure("losses_per_100", "Ball losses per 100 actions on the ball", IN_POSS, "{:.1f}", False),
    Measure("box_entries", "Box entries per match", IN_POSS, "{:.1f}", True),
    Measure("crosses_per_entry", "Crosses per final-third entry", IN_POSS, "{:.2f}", None),
    Measure("take_ons", "Take-ons per match", IN_POSS, "{:.1f}", None),
    Measure(
        "directness", "Directness: metres advanced per second on the ball", IN_POSS, "{:.2f}", None
    ),  # fmt: skip
    # out of possession
    Measure("ppda", "PPDA (opponent passes per defensive action)", OUT_POSS, "{:.1f}", False),
    Measure("high_turnovers", "High turnovers per match", OUT_POSS, "{:.1f}", True),
    Measure("counterpress_share", "Pressures that are counter-pressures", OUT_POSS, "{:.0%}", None),
    Measure(
        "defensive_line_height", "Defensive line height, m from goal", OUT_POSS, "{:.0f}", None
    ),
    Measure("defenders_near_ball", "Defenders within 15 m of the ball", OUT_POSS, "{:.2f}", True),
    Measure("team_length", "Team length out of possession, m", OUT_POSS, "{:.1f}", None),
    Measure("pressing_distance", "Pressing distance to the carrier, m", OUT_POSS, "{:.2f}", False),
    Measure("regain_height", "Regain height, m from own goal", OUT_POSS, "{:.0f}", None),
    Measure("aerial_win_rate", "Aerial duels won", OUT_POSS, "{:.0%}", True),
    Measure("fouls_per_opp_poss", "Fouls per opponent possession", OUT_POSS, "{:.2f}", None),
    Measure(
        "tackles_interceptions_padj",
        "Tackles and interceptions per match, adjusted",
        OUT_POSS,
        "{:.1f}",
        True,
    ),  # fmt: skip
    # chances created
    Measure("npxg", "Non-penalty xG per match", CREATED, "{:.2f}", True),
    Measure("xg_per_shot", "Non-penalty xG per shot", CREATED, "{:.3f}", True),
    Measure("box_shot_share", "Shots from inside the box", CREATED, "{:.0%}", True),
    Measure("clear_look_share", "Shots with at most one body in the way", CREATED, "{:.0%}", True),
    Measure("finishing", "Non-penalty goals minus xG", CREATED, "{:+.1f}", True),
    Measure("header_share", "Headers among shots", CREATED, "{:.0%}", None),
    Measure("top_player_share", "Top player's share of xG + xA", CREATED, "{:.0%}", None),
    Measure("possessions_to_shot", "Possessions ending in a shot", CREATED, "{:.1%}", True),
    # chances conceded
    Measure("xg_against", "xG conceded per match", CONCEDED, "{:.2f}", False),
    Measure(
        "central_box_conceded", "Shots conceded from the central box", CONCEDED, "{:.0%}", False
    ),
    Measure(
        "conceded_after_regain",
        "Shots conceded within 15 s of losing the ball",
        CONCEDED,
        "{:.0%}",
        False,
    ),  # fmt: skip
    Measure(
        "bodies_in_cone_conceded", "Bodies in the way of shots conceded", CONCEDED, "{:.2f}", True
    ),  # fmt: skip
    Measure(
        "goals_vs_xg_conceded", "Non-penalty goals conceded minus xG", CONCEDED, "{:+.1f}", False
    ),  # fmt: skip
    # set pieces
    Measure("set_piece_xg_share", "Set-piece share of xG", SET_PIECES, "{:.0%}", None),
    Measure("set_piece_xg_against", "Set-piece xG conceded per match", SET_PIECES, "{:.2f}", False),
    Measure("short_corners", "Corners played short", SET_PIECES, "{:.0%}", None),
    Measure("near_side_corners", "Crossed corners to the near side", SET_PIECES, "{:.0%}", None),
    Measure("shots_per_corner", "Shots per corner", SET_PIECES, "{:.2f}", True),
    Measure("penalties_won", "Penalties won per match", SET_PIECES, "{:.2f}", True),
    # game state
    Measure("late_xg_share", "Share of npxG after minute 75", STATE, "{:.0%}", None),
    Measure(
        "chasing_npxg_gain", "npxG per 90 when trailing minus when level", STATE, "{:+.2f}", True
    ),  # fmt: skip
]
BY_KEY = {m.key: m for m in MEASURES}


def in_box(x: pd.Series, y: pd.Series) -> pd.Series:
    return (x >= BOX_X) & y.between(*BOX_Y)


def to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    return np.hypot(105 - x, 34 - y)


def ratio(top: pd.Series, bottom: pd.Series) -> pd.Series:
    """top / bottom per team, missing where the bottom is zero or absent."""
    return top.reindex(bottom.index).fillna(0) / bottom.replace(0, np.nan)


def tables() -> dict[str, pd.DataFrame]:
    """The gold and silver tables the profile reads, without the shootout."""
    play = lambda t: t[t["period_id"] < data.SHOOTOUT]  # noqa: E731
    events = data.events()
    return {
        "team_match": data.gold("team_match"),
        "passes": play(data.gold("passes")),
        "shots": play(data.gold("shots")),
        "possessions": play(data.gold("possessions")).query("n_actions > 0"),
        "actions": play(data.gold("actions")),
        "extra": play(data.gold("events_extra")),
        "player_match": data.gold("player_match"),
        "events": events,
        "goals": data.goals(events),
    }


def profile(t: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """One row per team (by name), one column per measure, in catalogue order."""
    t = t or tables()
    tm, passes, shots = t["team_match"], t["passes"], t["shots"]
    poss, acts, extra, pm = t["possessions"], t["actions"], t["extra"], t["player_match"]
    team = tm.groupby("team_id")
    n_matches = team.size()
    possessions = poss.groupby("team_id").size()
    out = pd.DataFrame(index=n_matches.index)
    per_match = lambda counts: ratio(counts, n_matches)  # noqa: E731

    # --- in possession
    out["possession_share"] = team["possession_share"].mean()
    by = passes.groupby("team_id")
    out["pass_completion"] = ratio(by["is_complete"].sum(), by.size())
    open_play = passes[passes["pass_type"].isin(OPEN_PLAY_PASSES)]
    by = open_play.groupby("team_id")
    out["long_ball_share"] = ratio(by["is_long_ball"].sum(), by.size())
    kicks = passes[passes["pass_type"] == "goalkick"].groupby("team_id")["length"]
    out["goal_kicks_short"] = ratio(kicks.apply(lambda d: (d < LONG_BALL).sum()), kicks.size())
    progressive = passes[passes["is_progressive"] & passes["is_complete"]]
    out["progressive_passes_per_poss"] = ratio(progressive.groupby("team_id").size(), possessions)
    carries = progressive_carries(acts)
    out["progressive_carries_per_poss"] = ratio(carries.groupby("team_id").size(), possessions)
    ends = pd.concat([progressive[["team_id", "end_y"]], carries[["team_id", "end_y"]]])
    central = ends["end_y"].between(*CENTRE_CHANNEL)
    out["central_progression"] = ratio(central.groupby(ends["team_id"]).sum(),
                                       ends.groupby("team_id").size())  # fmt: skip
    out["field_tilt"] = team["field_tilt"].mean()
    out["xt_per_poss"] = ratio(acts.groupby("team_id")["xt"].sum(), possessions)
    by = pm.groupby("team_id")
    framed = by[["framed_passes", "framed_carries", "framed_receipts",
                 "opponents_bypassed_by_passes", "opponents_bypassed_by_carries",
                 "line_breaking_passes", "receipts_between_lines",
                 "receipts_under_pressure"]].sum()  # fmt: skip
    out["bypassed_per_pass"] = framed["opponents_bypassed_by_passes"] / framed["framed_passes"]
    out["bypassed_per_carry"] = framed["opponents_bypassed_by_carries"] / framed["framed_carries"]
    out["line_breaking_share"] = framed["line_breaking_passes"] / framed["framed_passes"]
    out["between_lines_share"] = framed["receipts_between_lines"] / framed["framed_receipts"]
    out["under_pressure_share"] = framed["receipts_under_pressure"] / framed["framed_receipts"]
    by = open_play.groupby("team_id")
    out["back_pass_share"] = ratio(by["direction"].apply(lambda d: (d == "backward").sum()),
                                   by.size())  # fmt: skip
    out["high_press_completion_gap"] = completion_gap(passes, tm)
    losses = ball_losses(acts, extra)
    by = losses.groupby("team_id")
    out["losses_own_third"] = ratio(by["x"].apply(lambda x: (x < OWN_THIRD).sum()), by.size())
    on_ball = acts[acts["team_id"] == acts["possession_team_id"]].groupby("team_id").size()
    out["losses_per_100"] = ratio(by.size(), on_ball) * 100
    box_carries = carries_into(acts, lambda x, y: in_box(x, y))
    entries = passes[passes["into_box"] & passes["is_complete"]].groupby("team_id").size()
    out["box_entries"] = per_match(entries.add(box_carries, fill_value=0))
    third = passes[passes["into_final_third"] & passes["is_complete"]].groupby("team_id").size()
    third = third.add(carries_into(acts, lambda x, y: x >= FINAL_THIRD), fill_value=0)
    crosses = passes[passes["pass_type"] == "cross"].groupby("team_id").size()
    out["crosses_per_entry"] = ratio(crosses, third)
    out["take_ons"] = per_match(acts[acts["type_name"] == "take_on"].groupby("team_id").size())
    out["directness"] = directness(acts, poss)

    # --- out of possession
    out["ppda"] = team["ppda"].mean()
    out["high_turnovers"] = team["high_turnovers"].mean()
    out["counterpress_share"] = ratio(team["counterpressures"].sum(), team["pressures"].sum())
    for col in ("defensive_line_height", "defenders_near_ball", "team_length",
                "pressing_distance"):  # fmt: skip
        out[col] = team[col].mean()
    out["regain_height"] = regains(acts, extra).groupby("team_id")["x"].mean()
    aerials = extra[extra["event_type"] == "aerial_duel"].groupby("team_id")["won"]
    out["aerial_win_rate"] = ratio(aerials.sum(), aerials.count())
    opp_possessions = against(poss, tm).groupby("defending_id")
    out["fouls_per_opp_poss"] = ratio(team["fouls_committed"].sum(), opp_possessions.size())
    duels = acts[acts["type_name"].isin(["tackle", "interception"])]
    counts = duels.groupby(["game_id", "team_id"]).size()
    shares = tm.set_index(["game_id", "team_id"])["possession_share"]
    adjusted = counts.reindex(shares.index, fill_value=0) * 0.5 / (1 - shares)
    out["tackles_interceptions_padj"] = adjusted.groupby("team_id").mean()

    # --- chances created
    np_shots = shots[shots["shot_type"] != "penalty"]
    by = np_shots.groupby("team_id")
    out["npxg"] = team["npxg"].mean()
    out["xg_per_shot"] = ratio(by["xg"].sum(), by.size())
    out["box_shot_share"] = ratio(
        np_shots[in_box(np_shots["x"], np_shots["y"])].groupby("team_id").size(), by.size()
    )
    framed_shots = np_shots[np_shots["opponents_in_cone"].notna()].groupby("team_id")
    out["clear_look_share"] = ratio(
        framed_shots["opponents_in_cone"].apply(lambda n: (n <= 1).sum()), framed_shots.size()
    )
    out["finishing"] = by["is_goal"].sum() - by["xg"].sum()
    out["header_share"] = ratio(shots[shots["body_part"] == "head"].groupby("team_id").size(),
                                shots.groupby("team_id").size())  # fmt: skip
    involvement = pm.assign(both=pm["npxg"] + pm["xa"]).groupby(["team_id", "player_id"])["both"]
    involvement = involvement.sum().groupby("team_id")
    out["top_player_share"] = involvement.max() / involvement.sum()
    out["possessions_to_shot"] = ratio(team["possessions_ending_in_shot"].sum(), possessions)

    # --- chances conceded
    faced = against(np_shots, tm).groupby("defending_id")
    out["xg_against"] = team["xg_against"].mean()
    central = against(np_shots[(np_shots["x"] >= BOX_X)
                               & np_shots["y"].between(*CENTRAL_BOX_Y)], tm)  # fmt: skip
    out["central_box_conceded"] = ratio(central.groupby("defending_id").size(), faced.size())
    quick = against(shots_after_regain(np_shots, acts, poss), tm)
    out["conceded_after_regain"] = ratio(quick.groupby("defending_id").size(), faced.size())
    out["bodies_in_cone_conceded"] = faced["opponents_in_cone"].mean()
    out["goals_vs_xg_conceded"] = faced["is_goal"].sum() - faced["xg"].sum()

    # --- set pieces
    out["set_piece_xg_share"] = ratio(team["set_piece_xg"].sum(), team["xg_for"].sum())
    spx = tm.set_index(["game_id", "team_id"])["set_piece_xg"].rename("spx").reset_index()
    spx_against = tm.merge(spx, left_on=["game_id", "opponent_id"],
                           right_on=["game_id", "team_id"], suffixes=("", "_opp"))  # fmt: skip
    out["set_piece_xg_against"] = spx_against.groupby("team_id")["spx"].mean()
    corners = passes[passes["pass_type"].isin(["corner_short", "corner_crossed"])]
    by = corners.groupby("team_id")
    out["short_corners"] = ratio(by["pass_type"].apply(lambda p: (p == "corner_short").sum()),
                                 by.size())  # fmt: skip
    crossed = corners[corners["pass_type"] == "corner_crossed"]
    same_side = (crossed["end_y"] < 34) == (crossed["start_y"] < 34)
    near = same_side & ~crossed["end_y"].between(*POSTS_Y)
    out["near_side_corners"] = ratio(near.groupby(crossed["team_id"]).sum(),
                                     crossed.groupby("team_id").size())  # fmt: skip
    out["shots_per_corner"] = ratio(shots_from_corners(shots, poss, t["events"]), by.size())
    out["penalties_won"] = team["penalties"].mean()

    # --- game state
    late = (np_shots["period_id"] > 2) | (
        (np_shots["period_id"] == 2) & (np_shots["time_seconds"] >= LATE)
    )
    out["late_xg_share"] = ratio(np_shots[late].groupby("team_id")["xg"].sum(),
                                 np_shots.groupby("team_id")["xg"].sum())  # fmt: skip
    out["chasing_npxg_gain"] = chasing(np_shots, t["events"], t["goals"])

    names = tm.drop_duplicates("team_id").set_index("team_id")["team_name"]
    out.index = out.index.map(names)
    out.index.name = "team"
    return out[[m.key for m in MEASURES]].sort_index()


def against(table: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Rows done by a team's opponents, with `defending_id` the team they were against."""
    sides = tm[["game_id", "team_id", "opponent_id"]].rename(
        columns={"team_id": "defending_id", "opponent_id": "team_id"}
    )
    return table.merge(sides, on=["game_id", "team_id"])


def progressive_carries(acts: pd.DataFrame) -> pd.DataFrame:
    """Carries (SPADL dribbles) ending at least 25% closer to the goal centre, as progressive
    passes in passes.sql."""
    c = acts[acts["type_name"] == "dribble"]
    return c[to_goal(c["end_x"], c["end_y"]) <= 0.75 * to_goal(c["start_x"], c["start_y"])]


def directness(acts: pd.DataFrame, poss: pd.DataFrame) -> pd.Series:
    """Per team, metres advanced towards the opponent's goal per second on the ball: over its
    possessions of 2+ actions, from the first action's start to the last one's end, divided
    by the possessions' duration. High: direct; low: patient."""
    own = acts[acts["team_id"] == acts["possession_team_id"]].sort_values("action_id")
    by = own.groupby(["game_id", "possession_id", "team_id"])
    chains = pd.DataFrame({"advance": by["end_x"].last() - by["start_x"].first(),
                           "actions": by.size()}).reset_index()  # fmt: skip
    chains = chains.merge(poss[["game_id", "possession_id", "team_id", "duration"]],
                          on=["game_id", "possession_id", "team_id"])  # fmt: skip
    chains = chains[(chains["actions"] >= 2) & (chains["duration"] > 0)]
    totals = chains.groupby("team_id")[["advance", "duration"]].sum()
    return totals["advance"] / totals["duration"]


def carries_into(acts: pd.DataFrame, zone) -> pd.Series:
    """Carries (SPADL dribbles) that start outside the zone and end in it, per team."""
    c = acts[acts["type_name"] == "dribble"]
    entering = ~zone(c["start_x"], c["start_y"]) & zone(c["end_x"], c["end_y"])
    return c[entering].groupby("team_id").size()


def regains(acts: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Where each team won the ball: recoveries and interceptions."""
    intercepted = acts.loc[acts["type_name"] == "interception", ["team_id", "start_x", "start_y"]]
    return pd.concat([
        extra.loc[extra["event_type"] == "recovery", ["team_id", "x", "y"]],
        intercepted.rename(columns={"start_x": "x", "start_y": "y"}),
    ])  # fmt: skip


def ball_losses(acts: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Where each team lost the ball in open play: failed passes and crosses, failed take-ons,
    miscontrols (own goals left out) and being tackled (dispossessed)."""
    failed = acts[
        (acts["type_name"].isin(OPEN_PLAY_PASSES + ("take_on",)) & (acts["result_name"] == "fail"))
        | ((acts["type_name"] == "bad_touch") & (acts["result_name"] != "owngoal"))
    ]
    tackled = extra[extra["event_type"] == "dispossessed"]
    return pd.concat([
        failed[["team_id", "start_x", "start_y"]].rename(columns={"start_x": "x", "start_y": "y"}),
        tackled[["team_id", "x", "y"]],
    ])  # fmt: skip


def completion_gap(passes: pd.DataFrame, tm: pd.DataFrame) -> pd.Series:
    """Completion of open-play passes from the own half against opponents holding a high line
    (above the median of all teams' matches, from 360) minus against the others; missing
    for a team that met only one kind."""
    lines = tm.set_index(["game_id", "team_id"])["defensive_line_height"]
    opp = tm.set_index(["game_id", "team_id"])["opponent_id"]
    opp_line = lines.reindex(pd.MultiIndex.from_arrays([opp.index.get_level_values(0), opp]))
    high = pd.Series(opp_line.to_numpy() > lines.median(), index=opp.index, name="high")
    build = passes[passes["pass_type"].isin(OPEN_PLAY_PASSES) & (passes["start_x"] < 52.5)]
    build = build.join(high, on=["game_id", "team_id"])
    rate = build.groupby(["team_id", "high"])["is_complete"].mean().unstack("high")
    return rate.get(True) - rate.get(False)


def shots_after_regain(shots: pd.DataFrame, acts: pd.DataFrame, poss: pd.DataFrame):
    """Shots within 15 s of the shooting team winning the ball in open play: its possession's
    first action isn't a restart (as high turnovers in team_match.sql)."""
    first = acts[acts["team_id"] == acts["possession_team_id"]].sort_values("action_id")
    first = first.groupby(["game_id", "possession_id", "team_id"]).first()
    regained = first[~first["type_name"].isin(RESTARTS)].reset_index()
    regained = regained.merge(poss[["game_id", "possession_id", "team_id", "start_time"]],
                              on=["game_id", "possession_id", "team_id"])  # fmt: skip
    s = shots.merge(regained[["game_id", "possession_id", "team_id", "start_time"]],
                    on=["game_id", "possession_id", "team_id"])  # fmt: skip
    return s[s["time_seconds"] - s["start_time"] <= QUICK]


def shots_from_corners(shots: pd.DataFrame, poss: pd.DataFrame, events: pd.DataFrame):
    """Per team, shots within 15 s of the start of a possession that began with a corner (as
    set-piece xG in team_match.sql)."""
    pattern = events.set_index("event_id")["extra"].map(lambda s: json.loads(s)["play_pattern"])
    s = shots.assign(play_pattern=shots["event_id"].map(pattern))
    s = s[s["play_pattern"] == "from_corner"].merge(
        poss[["game_id", "possession_id", "team_id", "start_time"]],
        on=["game_id", "possession_id", "team_id"],
    )
    return s[s["time_seconds"] - s["start_time"] <= QUICK].groupby("team_id").size()


def chasing(np_shots: pd.DataFrame, events: pd.DataFrame, goals: pd.DataFrame) -> pd.Series:
    """npxG per 90 while trailing minus while level; missing with under 45 minutes behind."""
    moments = np_shots.rename(columns={"game_id": "match_id", "period_id": "period",
                                       "time_seconds": "timestamp_s"})  # fmt: skip
    state = data.game_state(moments, goals)
    xg = np_shots.groupby(["team_id", state.rename("state")])["xg"].sum().unstack(fill_value=0)
    minutes = data.state_minutes(events, goals).groupby(["team_id", "state"])["minutes"].sum()
    minutes = minutes.unstack(fill_value=0)
    per90 = xg.reindex(minutes.index, fill_value=0) / minutes.replace(0, np.nan) * 90
    gain = per90.get("trailing") - per90.get("level")
    return gain.where(minutes.get("trailing", 0) >= MIN_STATE)
