"""The set pieces and game state page of the opposition report: corner and free-kick
deliveries, which corner routine leads to shots (Q2), set-piece xG for and against, and
when and in which game state the team creates and concedes."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from pitchline.reports import data, profile, style
from pitchline.reports.chances import shots_against
from pitchline.reports.charts import kpis
from pitchline.reports.context import Context

ROUTINES = ("short", "near side", "central", "far side")
# the last 38 m or so, for both delivery maps; anything further out is clipped
AROUND_BOX = {"half": True, "pad_bottom": -14}
PHASES = ("0-15", "15-30", "30-45+", "45-60", "60-75", "75-90+", "extra time")
STATES = ("leading", "level", "trailing")


def corners(ctx: Context) -> pd.DataFrame:
    """The team's corners with their routine and whether a shot followed within 15 s in the
    same possession: short, or crossed to the near side, between the posts, or the far side."""
    passes = ctx.of("passes")
    c = passes[passes["pass_type"].isin(["corner_short", "corner_crossed"])].copy()
    same_side = (c["end_y"] < 34) == (c["start_y"] < 34)
    between = c["end_y"].between(*profile.POSTS_Y)
    c["routine"] = np.select(
        [c["pass_type"] == "corner_short", between, same_side],
        ["short", "central", "near side"],
        default="far side",
    )
    shots = ctx.of("shots")[["game_id", "possession_id", "time_seconds"]]
    pairs = c[["game_id", "possession_id", "action_id", "time_seconds"]].merge(
        shots, on=["game_id", "possession_id"], suffixes=("", "_shot")
    )
    after = pairs["time_seconds_shot"] - pairs["time_seconds"]
    led = pairs.loc[after.between(0, profile.QUICK), "action_id"]
    c["shot_followed"] = c["action_id"].isin(set(led))
    return c


def routines(c: pd.DataFrame) -> pd.DataFrame:
    """Per routine: corners taken, those followed by a shot, and the rate."""
    table = c.groupby("routine")["shot_followed"].agg(corners="size", shots="sum")
    table = table.reindex(list(ROUTINES), fill_value=0)
    table["rate"] = table["shots"] / table["corners"].replace(0, np.nan)
    return table


def draw_corners(ax, ctx: Context, c: pd.DataFrame) -> None:
    """Crossed corners from each side as lines from the flag to where they ended; solid when
    a shot followed."""
    pitch = style.draw_pitch(ax, **AROUND_BOX)
    crossed = c[c["routine"] != "short"]
    colour = style.accent(ctx.team)
    for led, alpha, lw in ((False, 0.25, 0.8), (True, 0.9, 1.4)):
        rows = crossed[crossed["shot_followed"] == led]
        pitch.lines(rows["start_x"], rows["start_y"], rows["end_x"], rows["end_y"], ax=ax,
                    color=colour if led else style.MUTED, alpha=alpha, lw=lw, comet=True,
                    transparent=True, zorder=3, clip_on=True)  # fmt: skip
        pitch.scatter(rows["end_x"], rows["end_y"], ax=ax, s=14, zorder=4,
                      color=colour if led else style.NEUTRAL, edgecolor=style.PAPER,
                      lw=0.4, clip_on=True)  # fmt: skip
    short = (c["routine"] == "short").mean()
    ax.set_title(f"Corners: {len(c)} taken, {short:.0%} short", pad=4, fontsize=10)
    ax.text(0.0, -0.02, "Crossed corners. Coloured: a shot followed within 15 s.",
            transform=ax.transAxes, fontsize=7, color=style.MUTED, va="top")  # fmt: skip


def draw_free_kicks(ax, ctx: Context) -> None:
    """Where crossed free kicks ended (grey dots) and direct free-kick shots (circles sized by
    xG, goals solid)."""
    pitch = style.draw_pitch(ax, **AROUND_BOX)
    passes = ctx.of("passes")
    crossed = passes[passes["pass_type"] == "freekick_crossed"]
    colour = style.accent(ctx.team)
    pitch.scatter(crossed["end_x"], crossed["end_y"], ax=ax, s=16, color=style.NEUTRAL,
                  edgecolor=style.PAPER, lw=0.4, zorder=3, clip_on=True)  # fmt: skip
    shots = ctx.of("shots")
    direct = shots[shots["shot_type"] == "free_kick"]
    if len(direct):  # per-point alpha needs at least one point
        pitch.scatter(direct["x"], direct["y"], ax=ax, s=40 + 900 * direct["xg"], zorder=4,
                      color=colour, alpha=np.where(direct["is_goal"], 1, 0.45),
                      edgecolor=np.where(direct["is_goal"], style.INK, style.PAPER), lw=0.8,
                      clip_on=True)  # fmt: skip
    ax.set_title(f"Free kicks: {len(crossed)} crossed, {len(direct)} shot direct", pad=4,
                 fontsize=10)  # fmt: skip


def draw_routines(ax, ctx: Context, c: pd.DataFrame) -> None:
    """Q2: shots per corner by routine, with how often each was used."""
    table = routines(c)
    colour = style.accent(ctx.team)
    best = table["rate"].idxmax() if table["rate"].notna().any() else None
    tones = [colour if r == best else style.NEUTRAL for r in ROUTINES]  # the best stands out
    ax.barh(list(ROUTINES), table["rate"].fillna(0), color=tones, height=0.55)
    for i, r in enumerate(table.itertuples()):
        text = f" {r.rate:.0%} · {r.shots} of {r.corners}" if r.corners else " not used"
        ax.text(0 if np.isnan(r.rate) else r.rate, i, text, va="center", fontsize=7,
                color=style.INK)  # fmt: skip
    ax.invert_yaxis()
    ax.set_xlim(0, max(table["rate"].max(skipna=True) or 0.1, 0.1) * 1.6)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_title("Which corner routine leads to shots", pad=16, fontsize=10)
    ax.text(0, 1.02, "share followed by a shot within 15 s · shots of corners",
            transform=ax.transAxes, fontsize=7, color=style.MUTED)  # fmt: skip


def paired_bars(ax, labels, mine, theirs, colour, title, note) -> None:
    """For (team colour) and against (grey) side by side for each label."""
    x = np.arange(len(labels))
    ax.bar(x - 0.2, mine, width=0.38, color=colour)
    ax.bar(x + 0.2, theirs, width=0.38, color=style.NEUTRAL)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(np.max(mine), np.max(theirs)) * 1.35)  # room for the legend
    ax.tick_params(axis="x", labelsize=6.5, length=0)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, pad=16, fontsize=9.5)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=7, color=style.MUTED)
    ax.legend(handles=[Line2D([], [], color=colour, lw=5), Line2D([], [], color=style.NEUTRAL,
                                                                  lw=5)],
              labels=["for", "against"], fontsize=6.5, frameon=False, loc="upper right",
              handlelength=1)  # fmt: skip


def set_piece_by_match(ctx: Context) -> pd.DataFrame:
    """Per match in date order: set-piece xG for and against."""
    tm = ctx.tables["team_match"]
    mine = tm[tm["team_id"] == ctx.team_id].sort_values("match_date")
    theirs = tm.set_index(["game_id", "team_id"])["set_piece_xg"]
    return pd.DataFrame(
        {
            "opponent": [style.TEAM_CODES[o] for o in mine["opponent_name"]],
            "for": mine["set_piece_xg"].to_numpy(),
            "against": [
                theirs[(g, o)] for g, o in zip(mine["game_id"], mine["opponent_id"], strict=True)
            ],  # fmt: skip
        }
    )


def phase(period: pd.Series, seconds: pd.Series) -> pd.Series:
    """Each moment's 15-minute phase of the match; stoppage time joins the phase before it."""
    in_half = np.minimum(seconds // (15 * 60), 2)  # 0, 1 or 2 (the last with stoppage)
    bucket = np.where(period == 1, in_half, 3 + in_half).astype(int)
    labels = np.array(PHASES)[np.minimum(bucket, 5)]
    return pd.Series(np.where(period > 2, "extra time", labels), index=period.index)


def by_phase(ctx: Context) -> pd.DataFrame:
    """Non-penalty xG for and against in each phase of the match."""
    out = {}
    for side, shots in (("for", ctx.of("shots")), ("against", shots_against(ctx))):
        shots = shots[shots["shot_type"] != "penalty"]
        out[side] = shots.groupby(phase(shots["period_id"], shots["time_seconds"]))["xg"].sum()
    return pd.DataFrame(out).reindex(list(PHASES)).fillna(0)


def by_state(ctx: Context) -> pd.DataFrame:
    """Non-penalty xG for and against per 90 minutes while the team leads, is level and
    trails, with the minutes it spent in each."""
    goals, events = ctx.tables["goals"], ctx.tables["events"]
    out = {}
    for side, shots in (("for", ctx.of("shots")), ("against", shots_against(ctx))):
        shots = shots[shots["shot_type"] != "penalty"]
        moments = pd.DataFrame({"match_id": shots["game_id"], "team_id": ctx.team_id,
                                "period": shots["period_id"],
                                "timestamp_s": shots["time_seconds"]})  # fmt: skip
        out[side] = shots.groupby(data.game_state(moments, goals))["xg"].sum()
    minutes = data.state_minutes(events[events["match_id"].isin(ctx.matches["match_id"])], goals)
    minutes = minutes[minutes["team_id"] == ctx.team_id].groupby("state")["minutes"].sum()
    table = pd.DataFrame(out).reindex(list(STATES)).fillna(0)
    table["minutes"] = minutes.reindex(list(STATES)).fillna(0)
    per90 = table[["for", "against"]].div(table["minutes"].replace(0, np.nan), axis=0) * 90
    return per90.join(table["minutes"])


def page(ctx: Context) -> Figure:
    fig, grid = style.page(
        ctx.team,
        "Set pieces and game state",
        f"How {ctx.team} use and defend set pieces, and when they create and concede",
        len(ctx.matches),
        ctx.minutes,
    )
    kpis(fig, grid, ctx, ["set_piece_xg_share", "set_piece_xg_against", "shots_per_corner",
                          "late_xg_share"])  # fmt: skip
    c = corners(ctx)
    colour = style.accent(ctx.team)
    draw_corners(fig.add_subplot(grid[3:8, 0:4]), ctx, c)
    draw_free_kicks(fig.add_subplot(grid[3:8, 4:8]), ctx)
    draw_routines(fig.add_subplot(grid[3:7, 9:12]), ctx, c)
    sp = set_piece_by_match(ctx)
    paired_bars(fig.add_subplot(grid[9:12, 0:4]), sp["opponent"], sp["for"], sp["against"],
                colour, "Set-piece xG by match", "for and against, in date order")  # fmt: skip
    ph = by_phase(ctx)
    labels = [p.replace("extra time", "ET") for p in ph.index]
    paired_bars(fig.add_subplot(grid[9:12, 4:8]), labels, ph["for"], ph["against"], colour,
                "npxG by phase of the match",
                "15-minute phases; stoppage time counts in the one before")  # fmt: skip
    st = by_state(ctx)
    labels = [f"{s}\n{m:.0f} min" for s, m in zip(st.index, st["minutes"], strict=True)]
    paired_bars(fig.add_subplot(grid[9:12, 9:12]), labels, st["for"].fillna(0),
                st["against"].fillna(0), colour, "npxG per 90 by game state",
                "and the minutes spent in each")  # fmt: skip
    return fig
