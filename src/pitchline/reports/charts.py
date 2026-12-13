"""Chart parts shared by the report pages: names, colour ramps, KPI rows, per-match bars."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from pitchline.reports import profile, style
from pitchline.reports.context import Context
from pitchline.schema import PITCH_LENGTH, PITCH_WIDTH


def short_name(name: str) -> str:
    """A label for crowded charts: the nickname if it is one word, else the last word."""
    words = name.split()
    return words[0] if len(words) == 1 else words[-1]


def shade(team: str) -> LinearSegmentedColormap:
    """Paper to the team's colour, for heatmaps."""
    return LinearSegmentedColormap.from_list(team, [style.PAPER, style.accent(team)])


def kpis(fig: Figure, grid, ctx: Context, keys: list[str]) -> None:
    """A row of headline numbers with the team's place, across the top of the body."""
    width = 12 // len(keys)
    for i, key in enumerate(keys):
        m = profile.BY_KEY[key]
        place, of = ctx.place(key)
        ax = fig.add_subplot(grid[0:2, i * width : (i + 1) * width])
        style.kpi(ax, m.fmt.format(ctx.profile.loc[ctx.team, key]), m.label, ctx.team, place, of)


def clip_to_pitch(ax: Axes, artist) -> None:
    """Keep a filled shape (e.g. a density) inside the touchlines and goal lines."""
    artist.set_clip_path(Rectangle((0, 0), PITCH_LENGTH, PITCH_WIDTH, transform=ax.transData))


def match_bars(ax: Axes, ctx: Context, column: str, title: str, fmt: str = "{:.1f}") -> None:
    """One bar per match (by opponent code, in date order) for a team_match column, with the
    median of all teams' matches as a dashed line, its value in the title."""
    tm = ctx.tables["team_match"]
    mine = tm[tm["team_id"] == ctx.team_id].sort_values("match_date")
    values = mine[column].to_numpy(dtype=float)
    codes = [style.TEAM_CODES[o] for o in mine["opponent_name"]]
    ax.bar(codes, values, color=style.accent(ctx.team), width=0.62)
    for i, v in enumerate(values):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=style.INK)
    median = float(np.median(tm[column].dropna()))
    ax.axhline(median, color=style.MUTED, lw=0.8, ls=(0, (2, 2)), zorder=0)
    ax.set_title(f"{title} · median {fmt.format(median)}", fontsize=9.5, pad=8)
    ax.tick_params(axis="x", labelsize=7, length=0)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0, max(values.max(), median) * 1.18)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
