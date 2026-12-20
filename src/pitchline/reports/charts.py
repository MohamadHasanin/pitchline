"""Chart parts shared by the team and player reports: names, colour ramps, KPI rows, pitch
maps that take any rows (a team's or a player's), the profile pizza, and the full-profile
page (a verdict on every measure). They take a `Subject` (context.py), never a team as such."""

import textwrap

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mplsoccer import Pitch, PyPizza

from pitchline.reports import profile, style
from pitchline.reports.context import Context, Subject
from pitchline.reports.engine import Finding, Measure
from pitchline.schema import PITCH_LENGTH, PITCH_WIDTH

VERDICT_LABELS = {"high": "HIGH", "low": "LOW", "median": "median"}


def short_name(name: str) -> str:
    """A label for crowded charts: the nickname if it is one word, else the last word."""
    words = name.split()
    return words[0] if len(words) == 1 else words[-1]


def wrap(text: str, width: int) -> str:
    return textwrap.fill(text, width)


def shade(colour: str) -> LinearSegmentedColormap:
    """Paper to `colour`, for heatmaps."""
    return LinearSegmentedColormap.from_list(colour, [style.PAPER, colour])


def kpis(
    fig: Figure,
    grid,
    subject: Subject,
    keys: list[str],
    by_key: dict[str, Measure] = profile.BY_KEY,
) -> None:
    """A row of headline numbers with the subject's place, across the top of the body."""
    width = 12 // len(keys)
    for i, key in enumerate(keys):
        m = by_key[key]
        place, of = subject.place(key)
        ax = fig.add_subplot(grid[0:2, i * width : (i + 1) * width])
        value = m.fmt.format(subject.profile.loc[subject.name, key])
        style.kpi(ax, value, m.label, subject.colour, place, of)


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
    ax.bar(codes, values, color=ctx.colour, width=0.62)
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


# --- pitch maps: they take rows (a team's, a player's) in the acting side's frame


def progression_map(ax: Axes, moves: pd.DataFrame, colour: str) -> pd.Series:
    """Where progressive moves (start and end points) start, shaded on a 6 x 4 grid, with
    arrows for their usual direction from each zone; returns the share of moves ending in
    the left, centre and right channels."""
    pitch = style.draw_pitch(ax)
    bins = (6, 4)
    stats = pitch.bin_statistic(moves["start_x"], moves["start_y"], statistic="count", bins=bins)
    pitch.heatmap(stats, ax=ax, cmap=shade(colour), edgecolor=style.PAPER, lw=1, zorder=0,
                  alpha=0.9)  # fmt: skip
    pitch.flow(moves["start_x"], moves["start_y"], moves["end_x"], moves["end_y"], bins=bins,
               ax=ax, color=style.INK, arrow_type="same", arrow_length=6, width=2.2,
               headwidth=3, alpha=0.75, zorder=3)  # fmt: skip
    channel = pd.cut(moves["end_y"], [0, *profile.CENTRE_CHANNEL, 68.01],
                     labels=["left", "centre", "right"], include_lowest=True)  # fmt: skip
    return channel.value_counts(normalize=True)


def zone_map(ax: Axes, x: pd.Series, y: pd.Series, colour: str) -> None:
    """The share of the points in each of the 20 zones coaches use (wings, half-spaces,
    centre, boxes), shaded and labelled."""
    pitch = style.draw_pitch(ax)
    stats = pitch.bin_statistic_positional(x, y, statistic="count", positional="full",
                                           normalize=True)  # fmt: skip
    pitch.heatmap_positional(stats, ax=ax, cmap=shade(colour), edgecolors=style.PAPER, lw=1,
                             zorder=0, alpha=0.9)  # fmt: skip
    pitch.label_heatmap(stats, ax=ax, str_format="{:.0%}", exclude_zeros=True, fontsize=7,
                        color=style.INK, ha="center", va="center", zorder=3)  # fmt: skip


def density_map(ax: Axes, x: pd.Series, y: pd.Series, colour: str) -> Pitch:
    """A smooth density of the points, kept inside the pitch; returns the pitch to draw on."""
    pitch = style.draw_pitch(ax)
    before = len(ax.collections)
    pitch.kdeplot(x, y, ax=ax, fill=True, levels=40, thresh=0.08, cmap=shade(colour),
                  zorder=0)  # fmt: skip
    for artist in ax.collections[before:]:
        clip_to_pitch(ax, artist)
    return pitch


def shot_map(ax: Axes, shots: pd.DataFrame, colour: str, title: str) -> None:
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


# --- profile


def pizza(ax: Axes, labels: list[str], values: list[int], colour: str, title: str,
          note: str, shown: list[str] | None = None, label_size: float = 7) -> None:  # fmt: skip
    """Percentiles 0-100 as a pizza on a polar axis, one slice per label; `shown` puts other
    text in the value boxes (e.g. the raw value per 90) while slices keep the percentile."""
    chart = PyPizza(params=labels, background_color=style.PAPER,
                    straight_line_color=style.FAINT, last_circle_color=style.LINES,
                    other_circle_color=style.FAINT, other_circle_ls="-",
                    straight_line_lw=0.8, last_circle_lw=1, other_circle_lw=0.6,
                    inner_circle_size=12)  # fmt: skip
    chart.make_pizza(
        values, alt_text_values=shown, ax=ax, param_location=112,
        slice_colors=[colour] * len(values),
        value_colors=[style.PAPER] * len(values), value_bck_colors=[colour] * len(values),
        blank_alpha=0.12, kwargs_slices={"edgecolor": style.PAPER, "lw": 1.2, "zorder": 2},
        kwargs_params={"fontsize": label_size, "color": style.INK, "va": "center"},
        kwargs_values={"fontsize": 7, "color": style.PAPER, "zorder": 3,
                       "bbox": {"edgecolor": style.PAPER, "facecolor": colour,
                                "boxstyle": "round,pad=0.2", "lw": 1}},
    )  # fmt: skip
    ax.set_title(title, fontsize=10, pad=24)
    ax.text(0.5, -0.1, note, transform=ax.transAxes, ha="center", fontsize=7, color=style.MUTED)


def mini_strip(ax: Axes, values: pd.Series, highlight: str, colour: str) -> None:
    """A pool as small dots on one line, `highlight` in `colour`, the median a tick."""
    values = values.dropna()
    x = values.to_numpy(dtype=float)
    width_pt = ax.get_window_extent().width * 72 / ax.figure.dpi
    offsets = style.swarm(x, width_pt, size_pt=4) * 0.6
    mine = values.index == highlight
    ax.scatter(x[~mine], offsets[~mine], s=7, color=style.NEUTRAL, lw=0, zorder=2)
    ax.scatter(x[mine], offsets[mine], s=26, color=colour, edgecolor=style.PAPER, lw=0.6,
               zorder=3)  # fmt: skip
    ax.axvline(np.median(x), color=style.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    pad = np.ptp(x) * 0.05 or 1.0
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(-2.2, 2.2)
    ax.set_axis_off()


def profile_page(subject: Subject, rows: list[Finding], groups: tuple[str, ...], title: str,
                 subtitle: str) -> Figure:  # fmt: skip
    """A page of the full profile: for each group, every measure's verdict chip, label,
    value, rank, a mini strip of the pool, and the implication."""
    fig, _ = style.page(subject.team, title, subtitle, len(subject.matches), subject.minutes)
    colour = subject.colour
    tones = {"high": colour, "low": style.INK, "median": style.NEUTRAL}
    groups = tuple(g for g in groups if any(r.group == g for r in rows))  # none: no header
    y = 0.845
    # each group takes a header (1.6 rows) and a gap after it (0.4)
    step = 0.73 / (sum(1 for r in rows if r.group in groups) + 2.0 * len(groups))
    for group in groups:
        fig.text(0.05, y, group.capitalize(), fontsize=10.5, weight="bold", va="top")
        y -= step * 1.6
        for r in (r for r in rows if r.group == group):
            tone = tones[r.verdict]
            fig.text(0.05, y, VERDICT_LABELS[r.verdict], fontsize=6.5, weight="bold", va="top",
                     color=style.PAPER if r.verdict != "median" else style.MUTED,
                     bbox={"boxstyle": "round,pad=0.25", "facecolor": tone,
                           "edgecolor": "none"} if r.verdict != "median" else None)  # fmt: skip
            fig.text(0.1, y, r.label, fontsize=7.5, va="top", weight="semibold")
            fig.text(0.375, y, r.shown, fontsize=7.5, va="top", ha="right", color=tone
                     if r.verdict != "median" else style.INK)  # fmt: skip
            fig.text(0.385, y, r.rank, fontsize=7, va="top", color=style.MUTED)
            strip = fig.add_axes((0.505, y - step * 0.75, 0.12, step * 0.8))
            mini_strip(strip, subject.profile[r.key], subject.name, colour)
            fig.text(0.64, y, wrap(r.advice, 78), fontsize=7, va="top",
                     color=style.INK if r.verdict != "median" else style.MUTED)  # fmt: skip
            y -= step
        y -= step * 0.4
    return fig
