"""The out-of-possession page of the opposition report: how high and how compact the team
defends (360), where it wins the ball back, and how hard it presses, match by match."""

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from pitchline.reports import profile, style
from pitchline.reports.charts import clip_to_pitch, kpis, match_bars, shade
from pitchline.reports.context import Context
from pitchline.schema import PITCH_WIDTH


def block(table: pd.DataFrame) -> dict[str, float]:
    """The average block from team_match rows: back line (m from own goal), length, width."""
    return {
        "line": table["defensive_line_height"].mean(),
        "length": table["team_length"].mean(),
        "width": table["team_width"].mean(),
    }


def draw_block(ax, ctx: Context) -> None:
    """The team's average shape without the ball, against the median of all teams: it defends
    the goal on the left, its back line at the line height, the block as long and wide as
    its outfield players spread (360)."""
    tm = ctx.tables["team_match"]
    mine = block(tm[tm["team_id"] == ctx.team_id])
    median = {k: tm[c].median() for k, c in (("line", "defensive_line_height"),
                                            ("length", "team_length"),
                                            ("width", "team_width"))}  # fmt: skip
    pitch = style.draw_pitch(ax)
    colour = style.accent(ctx.team)
    for shape, kwargs in (
        (median, {"facecolor": "none", "edgecolor": style.MUTED, "ls": (0, (3, 2)), "lw": 1}),
        (mine, {"facecolor": colour, "alpha": 0.22, "edgecolor": "none"}),
    ):
        ax.add_patch(Rectangle((shape["line"], (PITCH_WIDTH - shape["width"]) / 2),
                               shape["length"], shape["width"], zorder=2, **kwargs))  # fmt: skip
    pitch.lines(mine["line"], (PITCH_WIDTH - mine["width"]) / 2, mine["line"],
                (PITCH_WIDTH + mine["width"]) / 2, ax=ax, color=colour, lw=3, zorder=3)  # fmt: skip
    bottom = (PITCH_WIDTH + mine["width"]) / 2
    ax.annotate(f"back line {mine['line']:.0f} m", (mine["line"], bottom),
                xytext=(0, -6), textcoords="offset points", ha="center", va="top", fontsize=7.5,
                weight="semibold", color=colour)  # fmt: skip
    ax.annotate(f"{mine['length']:.0f} m long · {mine['width']:.0f} m wide",
                (mine["line"] + mine["length"] / 2, (PITCH_WIDTH - mine["width"]) / 2),
                xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                color=style.INK)  # fmt: skip
    ax.set_title("Their average block without the ball (360)", pad=6)
    ax.text(0.0, -0.03, "Shaded: the team, defending the left goal. Dashed: the median of all "
            "teams. Length and width use frames that show all ten outfield players, so they "
            "lean compact.", transform=ax.transAxes, fontsize=7, color=style.MUTED, va="top",
            wrap=True)  # fmt: skip


def draw_regains(ax, ctx: Context) -> None:
    won = profile.regains(ctx.of("actions"), ctx.of("extra"))
    pitch = style.draw_pitch(ax)
    before = len(ax.collections)
    pitch.kdeplot(won["x"], won["y"], ax=ax, fill=True, levels=40, thresh=0.08,
                  cmap=shade(ctx.team), zorder=0)  # fmt: skip
    for artist in ax.collections[before:]:
        clip_to_pitch(ax, artist)
    height = ctx.profile.loc[ctx.team, "regain_height"]
    pitch.lines(height, 0, height, PITCH_WIDTH, ax=ax, color=style.INK, lw=1,
                linestyle=(0, (3, 2)), zorder=3)  # fmt: skip
    ax.annotate(f"average {height:.0f} m", (height, 0), xytext=(3, -4),
                textcoords="offset points", fontsize=7.5, weight="semibold", color=style.INK,
                va="top")  # fmt: skip
    place, of = ctx.place("regain_height")
    rank = "the highest" if place == 1 else f"{style.ordinal(place)} highest"
    ax.set_title(f"Where they win the ball: {len(won)} regains, {rank} of {of}", pad=6)


def page(ctx: Context) -> Figure:
    fig, grid = style.page(
        ctx.team,
        "Out of possession",
        f"How high and how compact {ctx.team} defend, where they win the ball, how hard they press",
        len(ctx.matches),
        ctx.minutes,
    )
    kpis(fig, grid, ctx, ["ppda", "high_turnovers", "defensive_line_height",
                          "pressing_distance"])  # fmt: skip
    draw_block(fig.add_subplot(grid[3:8, 0:6]), ctx)
    draw_regains(fig.add_subplot(grid[3:8, 6:12]), ctx)
    match_bars(fig.add_subplot(grid[9:12, 0:4]), ctx, "ppda",
               "PPDA by match (lower: harder press)")  # fmt: skip
    match_bars(fig.add_subplot(grid[9:12, 4:8]), ctx, "high_turnovers",
               "High turnovers by match", fmt="{:.0f}")  # fmt: skip
    match_bars(fig.add_subplot(grid[9:12, 8:12]), ctx, "defensive_line_height",
               "Line height by match, m (360)", fmt="{:.0f}")  # fmt: skip
    return fig
