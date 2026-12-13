"""The front pages of the reports: the cover of the team analysis (record, matches, profile
pizza), and the summary and full-profile pages of the opposition report (findings with
their 24-team strips, how to beat them, and a verdict on every measure)."""

import json
import textwrap

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mplsoccer import PyPizza

from pitchline.adapters.statsbomb import SILVER_DIR
from pitchline.reports import profile, style
from pitchline.reports.context import Context

# the pizza on the cover: a few measures per phase, with short labels
PIZZA = {
    "possession_share": "Possession",
    "pass_completion": "Pass\ncompletion",
    "progressive_passes_per_poss": "Progressive\npasses",
    "line_breaking_share": "Line-breaking\npasses",
    "between_lines_share": "Between\nthe lines",
    "ppda": "Pressing\n(PPDA)",
    "high_turnovers": "High\nturnovers",
    "defensive_line_height": "Line\nheight",
    "aerial_win_rate": "Aerials\nwon",
    "npxg": "npxG",
    "xg_per_shot": "xG per\nshot",
    "xg_against": "xG\nconceded",
    "set_piece_xg_share": "Set-piece\nxG share",
}
VERDICT_TONES = {"high": "accent", "low": style.INK, "median": style.NEUTRAL}
# the full profile's pages: phases that fit together on a page
PROFILE_PAGES = (
    (profile.IN_POSS,),
    (profile.OUT_POSS, profile.CREATED),
    (profile.CONCEDED, profile.SET_PIECES, profile.STATE),
)


# --- the record


def shootouts(ctx: Context) -> dict[str, tuple[int, int]]:
    """For each of the team's matches that went to penalties: (its kicks scored, theirs)."""
    events = data_events(ctx)
    kicks = events[(events["period"] == 5) & (events["event_type"] == "shot")]
    scored = kicks["extra"].map(lambda s: json.loads(s).get("result") == "goal")
    out = {}
    for match_id, rows in kicks.groupby("match_id"):
        goals = scored[rows.index].groupby(rows["team_id"]).sum()
        if ctx.team_id in goals.index:
            out[match_id] = (int(goals[ctx.team_id]), int(goals.drop(ctx.team_id).iloc[0]))
    return out


def data_events(ctx: Context) -> pd.DataFrame:
    """All silver events of the team's matches, the shootout included."""
    return pd.concat(
        pd.read_parquet(SILVER_DIR / f"{m}.parquet") for m in ctx.matches["match_id"]
    ).reset_index(drop=True)


def results(ctx: Context) -> pd.DataFrame:
    """The team's matches in date order: stage, opponent, score, result, formations."""
    tm = ctx.tables["team_match"]
    mine = tm[tm["team_id"] == ctx.team_id].set_index("game_id")
    pens = shootouts(ctx)
    rows = []
    for m in ctx.matches.itertuples():
        r = mine.loc[m.match_id]
        score = f"{r.goals_for}–{r.goals_against}"
        result = r.result
        if m.match_id in pens:
            ours, theirs = pens[m.match_id]
            result = "W" if ours > theirs else "L"
            score += f" ({ours}–{theirs} pens)"
        rows.append({"date": m.match_date.strftime("%d %b"), "stage": m.stage,
                     "opponent": m.opponent, "score": score, "result": result,
                     "formation": m.formation, "against": m.opponent_formation})  # fmt: skip
    return pd.DataFrame(rows)


def record_line(table: pd.DataFrame) -> str:
    """e.g. 'W6 D1 L0' over the matches, shootouts counted as decided."""
    counts = table["result"].value_counts()
    return " ".join(f"{k}{counts.get(k, 0)}" for k in ("W", "D", "L"))


# --- cover (team analysis)


def quality_percentiles(ctx: Context) -> pd.Series:
    """Percentile 0-100 of each pizza measure, oriented so more is better for quality
    measures (e.g. a low PPDA scores high), and plain for measures of style."""
    pct = profile.percentiles(ctx.profile).loc[ctx.team, list(PIZZA)]
    flip = [k for k in PIZZA if profile.BY_KEY[k].better is False]
    pct[flip] = 1 - pct[flip]
    return (pct * 100).round().astype(int)


def draw_pizza(ax, ctx: Context) -> None:
    values = quality_percentiles(ctx)
    colour = style.accent(ctx.team)
    pizza = PyPizza(params=list(PIZZA.values()), background_color=style.PAPER,
                    straight_line_color=style.FAINT, last_circle_color=style.LINES,
                    other_circle_color=style.FAINT, other_circle_ls="-",
                    straight_line_lw=0.8, last_circle_lw=1, other_circle_lw=0.6,
                    inner_circle_size=12)  # fmt: skip
    pizza.make_pizza(
        values.tolist(), ax=ax, param_location=112, slice_colors=[colour] * len(values),
        value_colors=[style.PAPER] * len(values), value_bck_colors=[colour] * len(values),
        blank_alpha=0.12, kwargs_slices={"edgecolor": style.PAPER, "lw": 1.2, "zorder": 2},
        kwargs_params={"fontsize": 7, "color": style.INK, "va": "center"},
        kwargs_values={"fontsize": 7, "color": style.PAPER, "zorder": 3,
                       "bbox": {"edgecolor": style.PAPER, "facecolor": colour,
                                "boxstyle": "round,pad=0.2", "lw": 1}},
    )  # fmt: skip
    ax.set_title("Profile against the 24 teams", fontsize=10, pad=24)
    ax.text(0.5, -0.1, "Percentile among the 24 teams. For pressing (PPDA) and xG conceded, "
            "higher is better.", transform=ax.transAxes, ha="center", fontsize=7,
            color=style.MUTED)  # fmt: skip


def draw_results(ax, table: pd.DataFrame, team: str) -> None:
    """The matches as a table: date, stage, opponent, score, result, both formations."""
    ax.set_axis_off()
    columns = [("date", 0.0), ("stage", 0.1), ("opponent", 0.31), ("score", 0.5),
               ("result", 0.68), ("formation", 0.74), ("against", 0.88)]  # fmt: skip
    titles = {"result": "", "formation": "Shape", "against": "Theirs"}
    for name, x in columns:
        ax.text(x, 1.0, titles.get(name, name.capitalize()), fontsize=7.5, color=style.MUTED,
                weight="semibold", transform=ax.transAxes, va="top")  # fmt: skip
    step = 0.85 / max(len(table), 1)
    for i, r in enumerate(table.itertuples()):
        y = 0.88 - i * step
        for name, x in columns:
            if name != "result":
                ax.text(x, y, getattr(r, name), fontsize=8, transform=ax.transAxes, va="top",
                        color=style.INK)  # fmt: skip
        tone = {"W": style.accent(team), "D": style.MUTED, "L": style.INK}[r.result]
        ax.text(0.68, y, r.result, fontsize=8, weight="bold", color=tone,
                transform=ax.transAxes, va="top")  # fmt: skip
        ax.plot([0, 1], [y + 0.02, y + 0.02], transform=ax.transAxes, color=style.FAINT, lw=0.6)


def cover_page(ctx: Context) -> Figure:
    table = results(ctx)
    tm = ctx.tables["team_match"]
    mine = tm[tm["team_id"] == ctx.team_id]
    shapes = ctx.matches["formation"].value_counts()
    fig, grid = style.page(
        ctx.team,
        f"{ctx.team}: team analysis",
        f"UEFA Euro 2024 · {record_line(table)} · goals {mine['goals_for'].sum()}–"
        f"{mine['goals_against'].sum()} · usual shape {shapes.index[0]}",
        len(ctx.matches),
        ctx.minutes,
    )
    for i, key in enumerate(["possession_share", "npxg", "xg_against", "ppda"]):
        m = profile.BY_KEY[key]
        place, of = ctx.place(key)
        style.kpi(fig.add_subplot(grid[0:2, i * 3 : (i + 1) * 3]),
                  m.fmt.format(ctx.profile.loc[ctx.team, key]), m.label, ctx.team, place,
                  of)  # fmt: skip
    ax = fig.add_subplot(grid[3:12, 0:6])
    draw_results(ax, table, ctx.team)
    ax.set_title("Matches", loc="left", pad=8)
    draw_pizza(fig.add_subplot(grid[3:11, 7:12], projection="polar"), ctx)
    return fig


# --- summary (opposition report)


def wrap(text: str, width: int) -> str:
    return textwrap.fill(text, width)


def summary_page(ctx: Context, chosen: list, beat: list[str]) -> Figure:
    table = results(ctx)
    fig, grid = style.page(
        ctx.team,
        f"{ctx.team}: opposition report",
        f"What sets them apart, and how to beat them · {record_line(table)} · usual shape "
        f"{ctx.matches['formation'].value_counts().index[0]}",
        len(ctx.matches),
        ctx.minutes,
    )
    colour = style.accent(ctx.team)
    for i, f in enumerate(chosen):
        top = 0.845 - i * 0.12
        fig.text(0.05, top - 0.005, f"{i + 1}", fontsize=16, weight="bold", color=colour,
                 va="top")  # fmt: skip
        fig.text(0.075, top, wrap(f.headline, 70), fontsize=9.5, weight="semibold", va="top")
        fig.text(0.075, top - 0.055, wrap(f.implication, 85), fontsize=8, color=style.MUTED,
                 va="top")  # fmt: skip
        m = profile.BY_KEY[f.key]
        strip = fig.add_axes((0.6, top - 0.085, 0.365, 0.07))  # level with its finding
        style.team_strip(
            strip, ctx.profile[f.key], ctx.team, "", m.fmt, m.better, show_place=False
        )  # the headline gives the rank
        strip.set_xticks([])  # the value and the place are in the label
    fig.add_artist(Rectangle((0.05, 0.085), 0.915, 0.13, color=colour, alpha=0.08,
                             transform=fig.transFigure, lw=0))  # fmt: skip
    fig.text(0.06, 0.2, "How to beat them", fontsize=11, weight="bold", va="top", color=colour)
    for i, tip in enumerate(beat):
        fig.text(0.06 + i * 0.305, 0.17, wrap(tip, 52), fontsize=8, va="top", color=style.INK)
    return fig


# --- full profile (opposition report)


def mini_strip(ax, values: pd.Series, team: str) -> None:
    """All teams as small dots on one line, the team's in its colour, the median a tick."""
    values = values.dropna()
    x = values.to_numpy(dtype=float)
    width_pt = ax.get_window_extent().width * 72 / ax.figure.dpi
    offsets = style.swarm(x, width_pt, size_pt=4) * 0.6
    mine = values.index == team
    ax.scatter(x[~mine], offsets[~mine], s=7, color=style.NEUTRAL, lw=0, zorder=2)
    ax.scatter(x[mine], offsets[mine], s=26, color=style.accent(team), edgecolor=style.PAPER,
               lw=0.6, zorder=3)  # fmt: skip
    ax.axvline(np.median(x), color=style.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    pad = np.ptp(x) * 0.05 or 1.0
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(-2.2, 2.2)
    ax.set_axis_off()


def profile_page(ctx: Context, rows: list, phases: tuple[str, ...], n: int, total: int):
    fig, _ = style.page(
        ctx.team,
        f"Full profile ({n} of {total})",
        "Every measure against the 24 teams: high or low = top or bottom quarter; "
        "the dot is the team, the tick the median",
        len(ctx.matches),
        ctx.minutes,
    )
    colour = style.accent(ctx.team)
    y = 0.845
    step = 0.73 / (sum(1 for r in rows if r.phase in phases) + 1.6 * len(phases))
    for phase in phases:
        fig.text(0.05, y, phase.capitalize(), fontsize=10.5, weight="bold", va="top")
        y -= step * 1.6
        for r in (r for r in rows if r.phase == phase):
            tone = colour if r.verdict == "high" else VERDICT_TONES[r.verdict]
            label = {"high": "HIGH", "low": "LOW", "median": "median"}[r.verdict]
            fig.text(0.05, y, label, fontsize=6.5, weight="bold", va="top",
                     color=style.PAPER if r.verdict != "median" else style.MUTED,
                     bbox={"boxstyle": "round,pad=0.25", "facecolor": tone,
                           "edgecolor": "none"} if r.verdict != "median" else None)  # fmt: skip
            fig.text(0.1, y, r.label, fontsize=7.5, va="top", weight="semibold")
            fig.text(0.375, y, r.shown, fontsize=7.5, va="top", ha="right", color=tone
                     if r.verdict != "median" else style.INK)  # fmt: skip
            fig.text(0.385, y, r.rank, fontsize=7, va="top", color=style.MUTED)
            strip = fig.add_axes((0.505, y - step * 0.75, 0.12, step * 0.8))
            mini_strip(strip, ctx.profile[r.key], ctx.team)
            fig.text(0.64, y, wrap(r.advice, 78), fontsize=7, va="top",
                     color=style.INK if r.verdict != "median" else style.MUTED)  # fmt: skip
            y -= step
        y -= step * 0.4
    return fig


def profile_pages(ctx: Context, rows: list) -> list[Figure]:
    return [
        profile_page(ctx, rows, phases, i + 1, len(PROFILE_PAGES))
        for i, phases in enumerate(PROFILE_PAGES)
    ]
