"""A player's full scouting profile, 4 pages, for any player with 180+ minutes:

1. Who he is: overall score, profile and fit for every role of his position, a pizza of
   his template (slices: percentile in his family; boxes: his value), summary, strengths
   and weaknesses.
2. On the ball: where he touches it, his progressive passes and carries, his shots (or
   his defending, or a keeper's distribution), and his 360 figures against his family.
3. Form and comparison: match by match, and the 5 most similar players in his family with
   where each is better and weaker.
4. Full profile: a verdict on every template metric.
"""

import textwrap

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from pitchline.reports import charts, engine, player_findings, positions, profile, style, templates
from pitchline.reports import players as players_mod
from pitchline.reports.context import PlayerContext

SHOOTERS = {positions.CM, positions.AM, positions.WG, positions.ST}  # page 2: a shot map
DEFENDERS = {positions.CB, positions.FB}  # page 2: defensive actions
PANEL_360 = {
    "opponents_bypassed_per_pass": ("Opponents bypassed per pass", "{:.2f}"),
    "opponents_bypassed_per_carry": ("Opponents bypassed per carry", "{:.2f}"),
    "line_breaking_share": ("Line-breaking passes", "{:.1%}"),
    "between_lines_share": ("Receptions between the lines", "{:.0%}"),
    "under_pressure_share": ("Receptions under pressure", "{:.0%}"),
    "space_on_receipt": ("Space on receiving, m", "{:.1f}"),
}


def subtitle(ctx: PlayerContext) -> str:
    row = ctx.row
    text = (f"{ctx.team} · {row['position']} ({row['position_share']:.0%} of his minutes) · "
            f"{ctx.family} · {ctx.minutes:.0f} minutes in {len(ctx.matches)} matches")  # fmt: skip
    if not row["ranked"]:
        text += " · small sample (under 270 minutes)"
    return text


def pool_noun(ctx: PlayerContext) -> str:
    return player_findings.POOLS[ctx.family]


def by_key(ctx: PlayerContext) -> dict[str, engine.Measure]:
    return {m.key: m for m in templates.measures(ctx.family)}


# --- page 1: who he is


def overall_place(ctx: PlayerContext) -> tuple[int, int]:
    family = ctx.players.table[ctx.players.table["family"] == ctx.family]["overall"]
    return int(family.rank(ascending=False, method="min")[ctx.name]), len(family)


def draw_roles(ax, ctx: PlayerContext) -> None:
    """His fit for every role of his position, the best in his team's colour."""
    names = [r.name for r in templates.roles(ctx.family)]
    fits = ctx.row[names].astype(float)
    tones = [ctx.colour if n == ctx.row["profile"] else style.NEUTRAL for n in names]
    ax.barh(names, fits, color=tones, height=0.6)
    for i, v in enumerate(fits):
        ax.text(v, i, f" {v:.0f}", va="center", fontsize=8, color=style.INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_title("Fit for each role of his position (0-100)", pad=6, fontsize=10)


def draw_read(fig: Figure, ctx: PlayerContext, read: player_findings.Scouting, top: float):
    """Summary, role, strengths and weaknesses as text, from `top` down the left half."""
    line = 0.017  # one line of 7.5 pt text, as a share of the page height
    summary = textwrap.fill(read.summary, 80)
    fig.text(0.05, top, summary, fontsize=10, weight="semibold", va="top")
    y = top - 0.024 * (summary.count("\n") + 1) - 0.008
    role = textwrap.fill(read.role, 105)
    fig.text(0.05, y, role, fontsize=7.5, color=style.MUTED, va="top")
    y -= line * (role.count("\n") + 1) + 0.015
    for title, items, tone in (("Strengths", read.strengths, ctx.colour),
                               ("Weaknesses", read.weaknesses, style.INK)):  # fmt: skip
        fig.text(0.05, y, title, fontsize=9.5, weight="bold", color=tone, va="top")
        y -= 0.026
        for f in items:
            headline = textwrap.fill(f.headline, 100)
            fig.text(0.06, y, headline, fontsize=7.5, va="top")
            y -= line * (headline.count("\n") + 1)
            fig.text(0.06, y, f.implication, fontsize=7, va="top", color=style.MUTED)
            y -= line + 0.006
        if not items:
            fig.text(0.06, y, "None in the top or bottom quarter of his position.", fontsize=7.5,
                     color=style.MUTED, va="top")  # fmt: skip
            y -= line + 0.006
        y -= 0.008


def draw_pizza(ax, ctx: PlayerContext) -> None:
    measures = templates.measures(ctx.family)
    pct = ctx.players.percentiles[ctx.family].loc[ctx.name]
    values = [0 if pd.isna(pct[m.key]) else int(round(pct[m.key])) for m in measures]
    raw = ctx.profile.loc[ctx.name]
    shown = ["–" if pd.isna(raw[m.key]) else m.fmt.format(raw[m.key]) for m in measures]
    labels = [textwrap.fill(m.label.replace(" (360)", "*"), 16) for m in measures]
    charts.pizza(ax, labels, values, ctx.colour, f"Against the {ctx.profile.shape[0]} "
                 f"{pool_noun(ctx)}", "Slice: percentile in his position, more is better (few "
                 "losses score high). Box: his value. * 360", shown=shown,
                 label_size=6.3)  # fmt: skip


def who_page(ctx: PlayerContext, read: player_findings.Scouting) -> Figure:
    fig, grid = style.page(ctx.team, ctx.name, subtitle(ctx), len(ctx.matches), ctx.minutes)
    place, of = overall_place(ctx)
    starts = int(ctx.matches["starter"].sum())
    style.kpi(fig.add_subplot(grid[0:2, 0:3]), f"{ctx.row['overall']:.0f}",
              f"Overall score among {pool_noun(ctx)}", ctx.colour, place, of)  # fmt: skip
    style.kpi(fig.add_subplot(grid[0:2, 3:6]), f"{ctx.row['profile_fit']:.0f}",
              f"Fit as {player_findings.article(ctx.row['profile'])} "
              f"{ctx.row['profile'].lower()}", ctx.colour)  # fmt: skip
    style.kpi(fig.add_subplot(grid[0:2, 6:9]), f"{ctx.minutes:.0f}",
              f"Minutes ({starts} starts in {len(ctx.matches)} matches)", ctx.colour)  # fmt: skip
    style.kpi(fig.add_subplot(grid[0:2, 9:12]), f"{ctx.row['position_share']:.0%}",
              f"Of his minutes at {ctx.row['position'].lower()}", ctx.colour)  # fmt: skip
    draw_roles(fig.add_subplot(grid[3:5, 2:6]), ctx)  # role names need the left margin
    draw_read(fig, ctx, read, top=0.53)
    draw_pizza(fig.add_subplot(grid[3:11, 6:12], projection="polar"), ctx)
    return fig


# --- page 2: on the ball


def draw_touches(ax, ctx: PlayerContext) -> None:
    acts = ctx.of("actions")
    acts = acts[acts["team_id"] == acts["possession_team_id"]]  # on the ball
    charts.density_map(ax, acts["start_x"], acts["start_y"], ctx.colour)
    ax.set_title(f"Where he has the ball: {len(acts)} actions", pad=6, fontsize=10)


def draw_moves(ax, ctx: PlayerContext) -> None:
    """Progressive passes (arrows, his colour) and carries (dashed lines)."""
    passes = ctx.of("passes")
    passes = passes[passes["is_progressive"] & passes["is_complete"]]
    carries = profile.progressive_carries(ctx.of("actions"))
    pitch = style.draw_pitch(ax)
    pitch.arrows(passes["start_x"], passes["start_y"], passes["end_x"], passes["end_y"], ax=ax,
                 color=ctx.colour, width=1.4, headwidth=4, headlength=4, alpha=0.75,
                 zorder=3)  # fmt: skip
    pitch.lines(carries["start_x"], carries["start_y"], carries["end_x"], carries["end_y"],
                ax=ax, color=style.INK, lw=1, linestyle=(0, (3, 2)), alpha=0.6,
                zorder=2)  # fmt: skip
    ax.set_title(f"Progressive passes ({len(passes)}) and carries ({len(carries)})", pad=6,
                 fontsize=10)  # fmt: skip
    ax.text(0.0, -0.03, "Arrows: passes. Dashed: carries.", transform=ax.transAxes,
            fontsize=7, color=style.MUTED, va="top")  # fmt: skip


def draw_defending(ax, ctx: PlayerContext) -> None:
    acts, extra = ctx.of("actions"), ctx.of("extra")
    pitch = style.draw_pitch(ax)
    kinds = {"tackle": ("o", ctx.colour), "interception": ("D", style.INK),
             "clearance": ("^", style.MUTED)}  # fmt: skip
    for kind, (marker, tone) in kinds.items():
        rows = acts[acts["type_name"] == kind]
        pitch.scatter(
            rows["start_x"],
            rows["start_y"],
            ax=ax,
            s=26,
            marker=marker,
            color=tone,
            edgecolor=style.PAPER,
            lw=0.5,
            zorder=3,
            label=f"{kind}s ({len(rows)})",
        )
    rec = extra[extra["event_type"] == "recovery"]
    pitch.scatter(rec["x"], rec["y"], ax=ax, s=14, color=style.NEUTRAL, zorder=2,
                  label=f"recoveries ({len(rec)})")  # fmt: skip
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=4, handletextpad=0.2,
              bbox_to_anchor=(0.5, 0.02), columnspacing=0.8)  # fmt: skip
    ax.set_title("His defending: where he wins the ball", pad=6, fontsize=10)


def draw_distribution(ax, ctx: PlayerContext) -> None:
    passes = ctx.of("passes")
    pitch = style.draw_pitch(ax)
    long = passes["is_long_ball"]
    for rows, tone in ((passes[~long], ctx.colour), (passes[long], style.NEUTRAL)):
        pitch.scatter(rows["end_x"], rows["end_y"], ax=ax, s=14, color=tone, alpha=0.8,
                      edgecolor=style.PAPER, lw=0.3, zorder=3)  # fmt: skip
    ax.set_title(f"Distribution: {len(passes)} passes, {(~long).mean():.0%} short (coloured)",
                 pad=6, fontsize=10)  # fmt: skip


def draw_shots(ax, ctx: PlayerContext) -> None:
    shots = ctx.of("shots")
    goals = int(shots["is_goal"].sum())
    line = (f"{len(shots)} shot{'' if len(shots) == 1 else 's'} · {shots['xg'].sum():.2f} xG · "
            f"{goals} goal{'' if goals == 1 else 's'}")  # fmt: skip
    charts.shot_map(ax, shots, ctx.colour, f"His shots: {line}")


def draw_360(fig: Figure, ctx: PlayerContext) -> None:
    """His 360 figures against his family: value, rank and a mini strip each."""
    family = ctx.players.table.index[ctx.players.table["family"] == ctx.family]
    pool = ctx.players.values.loc[family]
    fig.text(0.05, 0.36, "In the freeze frames (360): against the other "
             f"{pool_noun(ctx)}", fontsize=10, weight="semibold", va="top")  # fmt: skip
    for i, (key, (label, fmt)) in enumerate(PANEL_360.items()):
        x, y = 0.05 + (i % 2) * 0.47, 0.31 - (i // 2) * 0.07
        value = pool.loc[ctx.name, key]
        fig.text(x, y, label, fontsize=8, weight="semibold", va="top")
        if pd.isna(value):
            fig.text(x + 0.2, y, "too few framed events", fontsize=7.5, color=style.MUTED,
                     va="top")  # fmt: skip
            continue
        side = "high" if value >= pool[key].median() else "low"
        fig.text(x + 0.2, y, fmt.format(value), fontsize=8, color=ctx.colour, weight="bold",
                 va="top", ha="right")  # fmt: skip
        fig.text(x + 0.21, y, engine.rank_text(pool[key], ctx.name, side), fontsize=7,
                 color=style.MUTED, va="top")  # fmt: skip
        strip = fig.add_axes((x + 0.31, y - 0.035, 0.13, 0.04))
        charts.mini_strip(strip, pool[key], ctx.name, ctx.colour)


def ball_page(ctx: PlayerContext) -> Figure:
    fig, grid = style.page(ctx.team, f"{ctx.name}: on the ball", subtitle(ctx),
                           len(ctx.matches), ctx.minutes)  # fmt: skip
    role = next(r for r in templates.roles(ctx.family) if r.name == ctx.row["profile"])
    mine = ctx.profile.loc[ctx.name]
    # what defines his role, heaviest first, among the metrics he has a value for
    keys = [k for k in sorted(role.weights, key=role.weights.get, reverse=True)
            if pd.notna(mine[k])][:4]  # fmt: skip
    charts.kpis(fig, grid, ctx, keys, by_key=by_key(ctx))
    draw_touches(fig.add_subplot(grid[3:8, 0:4]), ctx)
    draw_moves(fig.add_subplot(grid[3:8, 4:8]), ctx)
    third = fig.add_subplot(grid[3:8, 8:12])
    if ctx.family in SHOOTERS:
        draw_shots(third, ctx)
    elif ctx.family in DEFENDERS:
        draw_defending(third, ctx)
    else:
        draw_distribution(third, ctx)
    draw_360(fig, ctx)
    return fig


# --- page 3: form and comparison


def form(ctx: PlayerContext) -> pd.DataFrame:
    """His matches in date order: opponent, minutes, VAEP and xT."""
    tm = ctx.tables["team_match"]
    tm = tm[tm["team_name"] == ctx.team].set_index("game_id")["opponent_name"]
    m = ctx.matches
    return pd.DataFrame({"opponent": m["game_id"].map(tm).map(style.TEAM_CODES).to_numpy(),
                         "minutes": m["minutes"].to_numpy(), "vaep": m["vaep"].to_numpy(),
                         "xt": m["xt"].to_numpy(), "starter": m["starter"].to_numpy()})  # fmt: skip


def draw_form(ax, ctx: PlayerContext) -> None:
    table = form(ctx)
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["vaep"], width=0.38, color=ctx.colour, label="VAEP")
    ax.bar(x + 0.2, table["xt"], width=0.38, color=style.NEUTRAL, label="xT")
    labels = [f"{o}\n{m:.0f}'{'' if s else ' (sub)'}" for o, m, s in
              zip(table["opponent"], table["minutes"], table["starter"], strict=True)]  # fmt: skip
    ax.set_xticks(x, labels)
    ax.axhline(0, color=style.FAINT, lw=0.8)
    ax.tick_params(axis="x", labelsize=7, length=0)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["left"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("Match by match: value added (VAEP) and threat (xT), with minutes", pad=6,
                 fontsize=10)  # fmt: skip


def comparison(ctx: PlayerContext) -> pd.DataFrame:
    """The 5 most similar players in his family, and on which quality metric each is most
    clearly better and weaker than him (by percentile in the family)."""
    sims = players_mod.similar(ctx.players, ctx.name)
    pct = ctx.players.percentiles[ctx.family]
    quality = [m.key for m in templates.measures(ctx.family) if m.better is not None]
    labels = {m.key: m.label for m in templates.measures(ctx.family)}
    rows = []
    for name, score in sims.items():
        gap = (pct.loc[name, quality] - pct.loc[ctx.name, quality]).dropna()
        row = ctx.players.table.loc[name]
        rows.append({"player": name, "team": row["team"], "profile": row["profile"],
                     "similarity": score, "overall": row["overall"],
                     "better": labels[gap.idxmax()] if gap.max() > 0 else "–",
                     "weaker": labels[gap.idxmin()] if gap.min() < 0 else "–"})  # fmt: skip
    return pd.DataFrame(rows)


def draw_comparison(fig: Figure, ctx: PlayerContext, top: float) -> None:
    table = comparison(ctx)
    fig.text(0.05, top, f"The 5 most similar {pool_noun(ctx)}", fontsize=11, weight="semibold",
             va="top")  # fmt: skip
    fig.text(0.05, top - 0.03, "Similarity: how alike the shape of the two profiles is "
             "(cosine of z-scores, 1 = the same). Better and weaker: his clearest gaps to "
             f"{ctx.name}.", fontsize=7, color=style.MUTED, va="top")  # fmt: skip
    columns = [("player", 0.05, "Player"), ("team", 0.22, "Team"), ("profile", 0.33, "Profile"),
               ("similarity", 0.5, "Similarity"), ("overall", 0.57, "Overall"),
               ("better", 0.64, "Better than him at"), ("weaker", 0.81, "Weaker at")]  # fmt: skip
    y = top - 0.075
    for _, x, title in columns:
        fig.text(x, y, title, fontsize=7.5, color=style.MUTED, weight="semibold", va="top")
    for r in table.itertuples():
        y -= 0.045
        for key, x, _ in columns:
            value = getattr(r, key)
            text = (
                f"{value:.2f}"
                if key == "similarity"
                else (f"{value:.0f}" if key == "overall" else textwrap.fill(str(value), 30))
            )
            fig.text(x, y, text, fontsize=8, va="top", color=style.INK,
                     weight="semibold" if key == "player" else "normal")  # fmt: skip


def form_page(ctx: PlayerContext) -> Figure:
    fig, grid = style.page(ctx.team, f"{ctx.name}: form and comparison", subtitle(ctx),
                           len(ctx.matches), ctx.minutes)  # fmt: skip
    draw_form(fig.add_subplot(grid[1:5, 0:12]), ctx)
    draw_comparison(fig, ctx, top=0.44)
    return fig


# --- page 4: full profile


def verdict_page(ctx: PlayerContext, read: player_findings.Scouting) -> Figure:
    groups = tuple(dict.fromkeys(m.group for m in templates.measures(ctx.family)))
    return charts.profile_page(
        ctx, read.full_profile, groups, f"{ctx.name}: full profile",
        f"Every metric against the {ctx.profile.shape[0]} {pool_noun(ctx)}: high or low = top "
        "or bottom quarter; the dot is him, the tick the median",
    )  # fmt: skip


def profile_pages(ctx: PlayerContext) -> list[Figure]:
    read = player_findings.scout(ctx.players, ctx.name)
    return [who_page(ctx, read), ball_page(ctx), form_page(ctx), verdict_page(ctx, read)]
