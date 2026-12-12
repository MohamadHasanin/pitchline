"""The chances page of the opposition report: the shots the team takes and concedes (with
360 context: bodies between the ball and the goal), where its xG comes from, who carries
the threat, and how its opponents get their chances (Q3)."""

import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from pitchline.reports import profile, style
from pitchline.reports.charts import kpis, short_name
from pitchline.reports.context import Context

SET_PIECE_PATTERNS = ("from_corner", "from_free_kick", "from_throw_in")
SOURCES = ("penalty", "set piece", "fast break", "open play")


def shots_against(ctx: Context) -> pd.DataFrame:
    """The opponents' shots in the team's matches, in the shooter's frame."""
    shots = profile.against(ctx.tables["shots"], ctx.tables["team_match"])
    return shots[shots["defending_id"] == ctx.team_id]


def sources(shots: pd.DataFrame, ctx: Context) -> pd.Series:
    """How each shot's chance came about: a penalty; a set piece (a corner, free kick or
    throw-in within 15 s, as set-piece xG in team_match.sql); a fast break (within 15 s of
    winning the ball in open play); or other open play."""
    t = ctx.tables
    extra = t["events"].set_index("event_id")["extra"]
    pattern = extra.map(lambda s: json.loads(s)["play_pattern"])
    starts = t["possessions"].set_index(["game_id", "possession_id", "team_id"])["start_time"]
    keys = pd.MultiIndex.from_frame(shots[["game_id", "possession_id", "team_id"]])
    since = shots["time_seconds"].to_numpy() - starts.reindex(keys).to_numpy()
    quick = since <= profile.QUICK
    regained = profile.shots_after_regain(shots, t["actions"], t["possessions"])
    fast = shots["event_id"].isin(regained["event_id"])
    label = np.select(
        [shots["shot_type"] == "penalty",
         shots["event_id"].map(pattern).isin(SET_PIECE_PATTERNS).to_numpy() & quick,
         fast],
        ["penalty", "set piece", "fast break"],
        default="open play",
    )  # fmt: skip
    return pd.Series(label, index=shots.index)


def draw_shots(ax, shots: pd.DataFrame, colour: str, title: str) -> None:
    """A half-pitch shot map: circles sized by xG, goals solid with a dark ring, the rest
    faint."""
    pitch = style.draw_pitch(ax, half=True, pad_bottom=-12)  # the attacking 40 m or so
    size = 30 + 900 * shots["xg"]
    misses = ~shots["is_goal"]
    pitch.scatter(shots.loc[misses, "x"], shots.loc[misses, "y"], s=size[misses], ax=ax,
                  color=colour, alpha=0.3, edgecolor=style.PAPER, lw=0.6, zorder=3)  # fmt: skip
    pitch.scatter(shots.loc[~misses, "x"], shots.loc[~misses, "y"], s=size[~misses], ax=ax,
                  color=colour, edgecolor=style.INK, lw=1, zorder=4)  # fmt: skip
    ax.set_title(title, pad=4, fontsize=10)


def shot_line(shots: pd.DataFrame) -> str:
    return f"{len(shots)} shots · {shots['xg'].sum():.1f} xG · {shots['is_goal'].sum()} goals"


def context_line(ctx: Context, key: str) -> str:
    """'<measure>: <value> (<place> of <n>)', e.g. for a 360 measure under a chart."""
    m = profile.BY_KEY[key]
    place, of = ctx.place(key)
    value = m.fmt.format(ctx.profile.loc[ctx.team, key])
    return f"{m.label}: {value} ({style.ordinal(place)} of {of})"


def draw_split(ax, ctx: Context) -> None:
    """xG for and against, split by how the chance came about."""
    mine, theirs = ctx.of("shots"), shots_against(ctx)
    split = pd.DataFrame({
        "For": mine.groupby(sources(mine, ctx))["xg"].sum(),
        "Against": theirs.groupby(sources(theirs, ctx))["xg"].sum(),
    }).reindex(list(SOURCES)).fillna(0).T  # fmt: skip
    # the team's colour for set pieces, greys for the rest, penalties as an outline: no two
    # look alike whatever the team's colour
    tones = {"penalty": (style.PAPER, style.INK), "set piece": (style.accent(ctx.team), None),
             "fast break": (style.MUTED, None), "open play": (style.NEUTRAL, None)}  # fmt: skip
    left = np.zeros(2)
    for source in SOURCES:
        fill, edge = tones[source]
        values = split[source].to_numpy()
        ax.barh(split.index, values, left=left, color=fill, edgecolor=edge or fill, lw=0.8,
                height=0.55, label=source)  # fmt: skip
        for i, (v, start) in enumerate(zip(values, left, strict=True)):
            if v >= 0.8:
                ax.text(start + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color=style.INK if source == "penalty" else style.PAPER,
                        weight="semibold")  # fmt: skip
        left += values
    for i, total in enumerate(left):
        ax.text(total, i, f"  {total:.1f} xG", va="center", fontsize=7.5, color=style.INK)
    ax.invert_yaxis()
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0),
              handlelength=1, columnspacing=1)  # fmt: skip
    ax.set_xlim(0, left.max() * 1.25)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_title("Where the xG comes from", pad=6, fontsize=10)


def draw_threats(ax, ctx: Context) -> None:
    """The team's top 6 players by non-penalty xG plus xA."""
    pm = ctx.of("player_match").groupby("player_name")[["npxg", "xa"]].sum()
    top = pm.assign(both=pm.sum(axis=1)).nlargest(6, "both")[::-1]
    names = [short_name(n) for n in top.index]
    colour = style.accent(ctx.team)
    ax.barh(names, top["npxg"], color=colour, height=0.6)
    ax.barh(names, top["xa"], left=top["npxg"], color=style.NEUTRAL, height=0.6)
    for i, v in enumerate(top["both"]):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=7, color=style.INK)
    ax.set_xlim(0, top["both"].max() * 1.15)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_title("Biggest threats", pad=16, fontsize=10)
    ax.text(0, 1.02, "npxG from shooting (colour) + xA from creating (grey)",
            transform=ax.transAxes, fontsize=7, color=style.MUTED)  # fmt: skip


def draw_conceded(ax, ctx: Context) -> None:
    """Q3: how opponents' shots came about, as shares of shots and of xG."""
    theirs = shots_against(ctx)
    source = sources(theirs, ctx)
    shares = pd.DataFrame({
        "shots": source.value_counts(normalize=True),
        "xG": theirs.groupby(source)["xg"].sum() / theirs["xg"].sum(),
    }).reindex(list(SOURCES)).fillna(0)  # fmt: skip
    y = np.arange(len(SOURCES))
    ax.barh(y - 0.18, shares["shots"], height=0.34, color=style.NEUTRAL)
    ax.barh(y + 0.18, shares["xG"], height=0.34, color=style.accent(ctx.team))
    for i, (s, x) in enumerate(zip(shares["shots"], shares["xG"], strict=True)):
        ax.text(s, i - 0.18, f" {s:.0%}", va="center", fontsize=6.5, color=style.MUTED)
        ax.text(x, i + 0.18, f" {x:.0%}", va="center", fontsize=6.5, color=style.INK)
    ax.set_yticks(y, list(SOURCES))
    ax.invert_yaxis()
    ax.set_xlim(0, max(shares.max()) * 1.3)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_title("How opponents get their chances", pad=16, fontsize=10)
    ax.text(0, 1.02, "share of their shots (grey) and of their xG (colour)",
            transform=ax.transAxes, fontsize=7, color=style.MUTED)  # fmt: skip


def page(ctx: Context) -> Figure:
    fig, grid = style.page(
        ctx.team,
        "Chances",
        f"The shots {ctx.team} create and concede, and where they come from",
        len(ctx.matches),
        ctx.minutes,
    )
    kpis(fig, grid, ctx, ["npxg", "xg_per_shot", "xg_against", "finishing"])
    mine, theirs = ctx.of("shots"), shots_against(ctx)
    ax = fig.add_subplot(grid[3:9, 0:4])
    draw_shots(ax, mine, style.accent(ctx.team), f"Shots taken\n{shot_line(mine)}")
    ax.text(0.5, -0.02, context_line(ctx, "clear_look_share"), transform=ax.transAxes,
            ha="center", va="top", fontsize=7, color=style.MUTED)  # fmt: skip
    ax.text(0.0, -0.12, "Circles sized by xG; goals solid. 360: bodies between the ball and "
            "the posts, keeper included.", transform=ax.transAxes, fontsize=7,
            color=style.MUTED, va="top")  # fmt: skip
    ax = fig.add_subplot(grid[3:9, 4:8])
    draw_shots(ax, theirs, style.MUTED, f"Shots conceded\n{shot_line(theirs)}")
    ax.text(0.5, -0.02, context_line(ctx, "bodies_in_cone_conceded"), transform=ax.transAxes,
            ha="center", va="top", fontsize=7, color=style.MUTED)  # fmt: skip
    draw_split(fig.add_subplot(grid[10:12, 0:7]), ctx)
    draw_threats(fig.add_subplot(grid[3:7, 9:12]), ctx)
    draw_conceded(fig.add_subplot(grid[8:12, 9:12]), ctx)
    return fig
