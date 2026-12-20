"""One look for every report page: a light print theme, the Inter font (bundled, SIL OFL), a
team accent colour, the 105 x 68 m pitch of the canonical frame, and the page parts: header,
KPI tile, 24-team strip and the StatsBomb credit footer that every page must carry.

Every chart shows one team in its accent colour against neutral grey for the rest, so the
subject team always stands out.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # reports only write files: no window, works on a headless machine

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from mplsoccer import Pitch, VerticalPitch  # noqa: E402

from pitchline.schema import PITCH_LENGTH, PITCH_WIDTH  # noqa: E402

FONTS_DIR = Path(__file__).parent / "assets" / "fonts"
FONT = "Inter"
A4_LANDSCAPE = (11.69, 8.27)  # inches

PAPER = "#FBFAF7"  # warm off-white: prints clean, easier on the eye than pure white
INK = "#16191F"  # titles and numbers
MUTED = "#6B717C"  # labels and secondary text
FAINT = "#E4E6EA"  # rules and tracks
NEUTRAL = "#B9BFC8"  # the other 23 teams
LINES = "#C3C8CF"  # pitch markings

# Kit colour of each team, or the flag's darker colour where the kit is white or yellow and
# would vanish on paper.
TEAM_COLOURS = {
    "Albania": "#D91E25",
    "Austria": "#C8102E",
    "Belgium": "#B5121B",
    "Croatia": "#D7141A",
    "Czech Republic": "#C1272D",
    "Denmark": "#C60C30",
    "England": "#14234B",
    "France": "#1F2E5C",
    "Georgia": "#C8102E",
    "Germany": "#1B1B1B",
    "Hungary": "#B1243A",
    "Italy": "#0066B3",
    "Netherlands": "#F36C21",
    "Poland": "#DC143C",
    "Portugal": "#9E1B32",
    "Romania": "#002B7F",
    "Scotland": "#1C2B5C",
    "Serbia": "#C6363C",
    "Slovakia": "#0B4EA2",
    "Slovenia": "#1E8E4E",
    "Spain": "#C60B1E",
    "Switzerland": "#D52B1E",
    "Turkey": "#E30A17",
    "Ukraine": "#0057B7",
}

# UEFA's three-letter codes, for labels where full names don't fit
TEAM_CODES = {
    "Albania": "ALB", "Austria": "AUT", "Belgium": "BEL", "Croatia": "CRO",
    "Czech Republic": "CZE", "Denmark": "DEN", "England": "ENG", "France": "FRA",
    "Georgia": "GEO", "Germany": "GER", "Hungary": "HUN", "Italy": "ITA", "Netherlands": "NED",
    "Poland": "POL", "Portugal": "POR", "Romania": "ROU", "Scotland": "SCO", "Serbia": "SRB",
    "Slovakia": "SVK", "Slovenia": "SVN", "Spain": "ESP", "Switzerland": "SUI",
    "Turkey": "TUR", "Ukraine": "UKR",
}  # fmt: skip


def use_theme() -> None:
    """Register the bundled fonts and set the house style for all later figures."""
    for path in sorted(FONTS_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": FAINT,
            "axes.facecolor": PAPER,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "pdf.fonttype": 42,  # embed TrueType, so text stays text in the PDF
        }
    )


def accent(team: str) -> str:
    """The team's accent colour."""
    return TEAM_COLOURS[team]


def pitch(half: bool = False, **kwargs) -> Pitch:
    """The canonical 105 x 68 m pitch (attacking left to right), or the attacking half,
    drawn vertically as is usual for shot maps."""
    style = {
        "pitch_type": "custom",
        "pitch_length": PITCH_LENGTH,
        "pitch_width": PITCH_WIDTH,
        "pitch_color": PAPER,
        "line_color": LINES,
        "linewidth": 1,
        "goal_type": "box",
        "corner_arcs": True,
        "line_zorder": 1,
    }
    style.update(kwargs)
    return VerticalPitch(half=True, **style) if half else Pitch(**style)


def draw_pitch(ax: Axes, half: bool = False, **kwargs) -> Pitch:
    """Draw the pitch on `ax` the way a coach reads it: the team attacks to the right (or up,
    on the half pitch) with its left wing on its left. Data has y = 0 on the team's left
    (StatsBomb's convention), but mplsoccer puts y = 0 at the bottom (on the right, on the
    half pitch), so that axis is flipped."""
    surface = pitch(half=half, **kwargs)
    surface.draw(ax=ax)
    if half:
        ax.invert_xaxis()
    else:
        ax.invert_yaxis()
    return surface


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, 4th, ..., 11th, 12th, 13th, 21st."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def rank(values: pd.Series, team: str, higher_is_better: bool | None = None) -> int:
    """The team's place among all teams: 1 is the best, or the highest when the measure is
    one of style rather than quality (None); ties share the higher place."""
    return int(values.rank(ascending=higher_is_better is False, method="min")[team])


def page(team: str, title: str, subtitle: str, matches: int, minutes: float,
         colour: str | None = None) -> tuple:  # fmt: skip
    """An A4 landscape page with the header and footer drawn; returns (figure, body grid),
    the grid being the 12 x 12 layout of the space between them. `team` labels the header
    in its colour, or in `colour` for a page about no one team (e.g. the tournament)."""
    colour = colour or accent(team)
    fig = plt.figure(figsize=A4_LANDSCAPE)
    fig.add_artist(  # the team's colour runs down the header's left edge
        plt.Rectangle((0.035, 0.885), 0.006, 0.07, color=colour, transform=fig.transFigure)
    )
    fig.text(0.05, 0.93, title, fontsize=20, weight="bold", va="center")
    fig.text(0.05, 0.895, subtitle, fontsize=10.5, color=MUTED, va="center")
    fig.text(0.965, 0.93, team.upper(), fontsize=10, weight="semibold", color=colour,
             ha="right", va="center")  # fmt: skip
    footer(fig, matches, minutes)
    grid = GridSpec(12, 12, figure=fig, left=0.05, right=0.965, top=0.845, bottom=0.085)
    return fig, grid


def footer(fig: Figure, matches: int, minutes: float) -> None:
    """The data credit StatsBomb's terms require, with what the page covers."""
    fig.add_artist(plt.Line2D([0.05, 0.965], [0.055, 0.055], color=FAINT, lw=0.8))
    covered = f"{matches} matches · {minutes:,.0f} minutes"
    fig.text(0.05, 0.035, f"Data: StatsBomb open data · UEFA Euro 2024 · {covered}",
             fontsize=7.5, color=MUTED, va="center")  # fmt: skip
    fig.text(0.965, 0.035, "pitchline", fontsize=7.5, weight="semibold", color=MUTED,
             ha="right", va="center")  # fmt: skip


def kpi(ax: Axes, value: str, label: str, colour: str, place: int | None = None, of: int = 24):
    """A headline number: the value, what it is, and its place in the pool, in `colour`."""
    ax.set_axis_off()
    ax.text(0, 0.62, value, fontsize=24, weight="bold", va="center", transform=ax.transAxes)
    ax.text(0, 0.22, label, fontsize=8.5, color=MUTED, va="center", transform=ax.transAxes)
    if place is not None:
        ax.text(0, 0.98, f"{ordinal(place)} of {of}", fontsize=8, weight="semibold",
                color=colour, va="top", transform=ax.transAxes)  # fmt: skip


def swarm(x: np.ndarray, width_pt: float, size_pt: float) -> np.ndarray:
    """Vertical offsets (in marker diameters) that keep dots on one axis from overlapping."""
    span = np.ptp(x) or 1.0
    pos = (x - x.min()) / span * width_pt  # dot centres in points along the axis
    offsets = np.zeros(len(x))
    placed: list[int] = []
    for i in np.argsort(x):
        for level in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            clear = all(
                abs(pos[i] - pos[j]) >= size_pt or abs(level - offsets[j]) >= 1 for j in placed
            )
            if clear:
                offsets[i] = level
                break
        placed.append(i)
    return offsets


def strip(
    ax: Axes,
    values: pd.Series,
    highlight: str,
    colour: str,
    label: str,
    fmt: str = "{:.1f}",
    higher_is_better: bool | None = None,
    show_place: bool = True,
) -> None:
    """A pool (e.g. the 24 teams, a position's players) as dots on one axis, `highlight`
    drawn in `colour` and labelled with its value and place (unless `show_place` is off,
    e.g. when a sentence beside it already says it), and the median marked: how unusual it
    is on this measure. Members without a value (e.g. never behind) are left out."""
    values = values.dropna()
    x = values.to_numpy(dtype=float)
    width_pt = ax.get_window_extent().width * 72 / ax.figure.dpi
    offsets = swarm(x, width_pt, size_pt=9)
    is_team = values.index == highlight
    ax.scatter(x[~is_team], offsets[~is_team], s=42, color=NEUTRAL, edgecolor=PAPER, lw=0.8,
               zorder=2)  # fmt: skip
    ax.scatter(x[is_team], offsets[is_team], s=95, color=colour, edgecolor=PAPER, lw=1.2,
               zorder=3)  # fmt: skip
    median = float(np.median(x))
    ax.axvline(median, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(median, -2.5, " median", fontsize=7, color=MUTED, ha="left", va="bottom")
    value = values[highlight]
    place = rank(values, highlight, higher_is_better)
    ax.annotate(
        f"{fmt.format(value)} · {ordinal(place)} of {len(values)}"
        if show_place
        else fmt.format(value),
        (value, offsets[is_team][0]),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8,
        weight="semibold",
        color=colour,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": PAPER, "edgecolor": "none"},
        zorder=4,
    )
    ax.set_ylim(-2.6, 2.9)
    pad = np.ptp(x) * 0.06 or 1.0
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.tick_params(axis="x", length=0, labelsize=7.5, pad=4)
    better = {True: "higher is better", False: "lower is better", None: "ranked from highest"}[
        higher_is_better
    ]
    ax.set_title(f"{label}  ", fontsize=9, weight="semibold", loc="left", pad=2)
    ax.text(1, 1.02, better, fontsize=7, color=MUTED, ha="right", va="bottom",
            transform=ax.transAxes)  # fmt: skip


use_theme()
