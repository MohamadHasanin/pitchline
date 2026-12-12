"""The in-possession pages of the opposition report.

Build-up: how the team keeps and moves the ball from the back (pass network of the usual XI,
build-up against a high line versus the others, goal kicks). Progression: where it moves
the ball forward, who breaks the opponent's lines and who receives between them (360), and
where it loses the ball.
"""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from pitchline.reports import profile, style
from pitchline.reports.context import Context

OPEN_PLAY = profile.OPEN_PLAY_PASSES
HALFWAY = 52.5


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


# --- build-up


def usual_xi(ctx: Context) -> pd.DataFrame:
    """The keeper and the 10 outfield players with the most minutes."""
    pm = ctx.of("player_match")
    minutes = pm.groupby(["player_id", "player_name", "position_group"], as_index=False)[
        "minutes"
    ].sum()
    keeper = minutes[minutes["position_group"] == "Goalkeeper"].nlargest(1, "minutes")
    outfield = minutes[minutes["position_group"] != "Goalkeeper"].nlargest(10, "minutes")
    return pd.concat([keeper, outfield])


def network(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(nodes, edges) of the usual XI's completed open-play passes to each other: nodes at the
    player's average position on the ball, sized by passes made and received; edges by the
    passes between two players either way. The receiver is whoever has the team's next
    action in the possession."""
    acts = ctx.of("actions").sort_values(["game_id", "action_id"])
    nxt = acts.groupby(["game_id", "possession_id"])["player_id"].shift(-1)
    passes = acts.assign(receiver=nxt)
    passes = passes[passes["type_name"].isin(OPEN_PLAY) & (passes["result_name"] == "success")]
    xi = usual_xi(ctx)
    ids = set(xi["player_id"])
    passes = passes[passes["player_id"].isin(ids) & passes["receiver"].isin(ids)]
    passes = passes[passes["player_id"] != passes["receiver"]]
    pair = np.sort(passes[["player_id", "receiver"]].to_numpy(), axis=1)
    edges = pd.DataFrame(pair, columns=["a", "b"]).value_counts().rename("passes").reset_index()
    on_ball = acts[acts["player_id"].isin(ids)].groupby("player_id")[["start_x", "start_y"]]
    nodes = xi.set_index("player_id").join(on_ball.mean())
    involved = pd.concat([passes["player_id"], passes["receiver"]]).value_counts()
    nodes["passes"] = involved.reindex(nodes.index, fill_value=0)
    return nodes, edges


def draw_network(ax, ctx: Context) -> None:
    nodes, edges = network(ctx)
    pitch = style.draw_pitch(ax)
    colour = style.accent(ctx.team)
    floor = max(10, len(ctx.matches) * 1.5)  # about one and a half a match, or more
    strong = edges[edges["passes"] >= floor]
    top = strong["passes"].max()
    for e in strong.itertuples():
        a, b = nodes.loc[e.a], nodes.loc[e.b]
        weight = e.passes / top
        pitch.lines(a.start_x, a.start_y, b.start_x, b.start_y, ax=ax, lw=1 + 7 * weight,
                    color=colour, alpha=0.15 + 0.55 * weight, zorder=2,
                    comet=False)  # fmt: skip
    size = 120 + 650 * nodes["passes"] / nodes["passes"].max()
    pitch.scatter(nodes["start_x"], nodes["start_y"], s=size, ax=ax, color=colour,
                  edgecolor=style.PAPER, lw=1.5, zorder=3)  # fmt: skip
    for n in nodes.itertuples():  # the name just under the circle, on a paper backing
        radius = np.sqrt(size[n.Index]) / 2
        pitch.annotate(short_name(n.player_name), (n.start_x, n.start_y), ax=ax,
                       xytext=(0, -radius - 2), textcoords="offset points", ha="center",
                       va="top", fontsize=7.5, weight="semibold", color=style.INK, zorder=4,
                       bbox={"boxstyle": "round,pad=0.15", "facecolor": style.PAPER,
                             "edgecolor": "none", "alpha": 0.8})  # fmt: skip
    hub = nodes["passes"].idxmax()
    ax.set_title(
        f"Pass network of the usual XI: the build-up runs through "
        f"{short_name(nodes.loc[hub, 'player_name'])}",
        pad=6,
    )
    ax.text(0.0, -0.03, f"Lines: {floor:.0f}+ completed open-play passes between two players, "
            "either way. Circles: average position on the ball, sized by passes made and "
            "received.", transform=ax.transAxes, fontsize=7, color=style.MUTED,
            va="top")  # fmt: skip


def build_up_by_opponent(ctx: Context) -> pd.DataFrame:
    """Per match: the opponent's defensive line height (360) and the team's completion of
    open-play passes from its own half."""
    tm = ctx.tables["team_match"]
    lines = tm.set_index(["game_id", "team_id"])["defensive_line_height"]
    mine = tm[tm["team_id"] == ctx.team_id]
    passes = ctx.of("passes")
    own_half = passes[passes["pass_type"].isin(OPEN_PLAY) & (passes["start_x"] < HALFWAY)]
    completion = own_half.groupby("game_id")["is_complete"].mean()
    return pd.DataFrame(
        {
            "opponent": mine["opponent_name"].to_numpy(),
            "line": [
                lines[(g, o)] for g, o in zip(mine["game_id"], mine["opponent_id"], strict=True)
            ],  # fmt: skip
            "completion": completion.reindex(mine["game_id"]).to_numpy(),
        }
    )


def draw_build_up(ax, ctx: Context) -> None:
    table = build_up_by_opponent(ctx)
    median = ctx.tables["team_match"]["defensive_line_height"].median()
    colour = style.accent(ctx.team)
    high = table["line"] > median
    ax.scatter(table["line"], table["completion"], s=70, zorder=3,
               color=np.where(high, colour, style.NEUTRAL), edgecolor=style.PAPER,
               lw=1)  # fmt: skip
    for r in table.itertuples():
        ax.annotate(r.opponent, (r.line, r.completion), xytext=(5, 0),
                    textcoords="offset points", fontsize=7, va="center",
                    color=style.INK)  # fmt: skip
    ax.axvline(median, color=style.MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.text(median, 1.0, " high line →", transform=ax.get_xaxis_transform(), fontsize=7,
            color=style.MUTED, va="top")  # fmt: skip
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Opponent's defensive line, m from their goal (360)", fontsize=7.5)
    ax.set_ylabel("Completion, own-half passes", fontsize=7.5)
    ax.tick_params(labelsize=7)
    gap = ctx.profile.loc[ctx.team, "high_press_completion_gap"]
    title = "Build-up against a high line"
    if pd.notna(gap):
        title += f": {gap:+.1%} completion"
    ax.set_title(title, pad=6)
    ax.margins(x=0.25, y=0.15)


def draw_goal_kicks(ax, ctx: Context) -> None:
    kicks = ctx.of("passes")
    kicks = kicks[kicks["pass_type"] == "goalkick"]
    pitch = style.draw_pitch(ax)
    short = kicks["length"] < profile.LONG_BALL
    colour = style.accent(ctx.team)
    pitch.scatter(kicks.loc[~short, "end_x"], kicks.loc[~short, "end_y"], ax=ax, s=28,
                  color=style.NEUTRAL, edgecolor=style.PAPER, lw=0.6, zorder=3)  # fmt: skip
    pitch.scatter(kicks.loc[short, "end_x"], kicks.loc[short, "end_y"], ax=ax, s=34,
                  color=colour, edgecolor=style.PAPER, lw=0.6, zorder=4)  # fmt: skip
    ax.set_title(f"Goal kicks: {short.mean():.0%} short (coloured), {len(kicks)} in all", pad=6)


def build_up_page(ctx: Context) -> Figure:
    fig, grid = style.page(
        ctx.team,
        "In possession: build-up",
        f"How {ctx.team} keep the ball and play out from the back",
        len(ctx.matches),
        ctx.minutes,
    )
    kpis(fig, grid, ctx, ["possession_share", "pass_completion", "goal_kicks_short",
                          "long_ball_share"])  # fmt: skip
    draw_network(fig.add_subplot(grid[3:12, 0:7]), ctx)
    draw_build_up(fig.add_subplot(grid[3:7, 8:12]), ctx)
    draw_goal_kicks(fig.add_subplot(grid[8:12, 7:12]), ctx)
    return fig


# --- progression and losses


def draw_progression(ax, ctx: Context) -> None:
    passes = ctx.of("passes")
    moves = pd.concat([
        passes[passes["is_progressive"] & passes["is_complete"]][
            ["start_x", "start_y", "end_x", "end_y"]],
        profile.progressive_carries(ctx.of("actions"))[["start_x", "start_y", "end_x", "end_y"]],
    ])  # fmt: skip
    pitch = style.draw_pitch(ax)
    bins = (6, 4)
    stats = pitch.bin_statistic(moves["start_x"], moves["start_y"], statistic="count", bins=bins)
    pitch.heatmap(stats, ax=ax, cmap=shade(ctx.team), edgecolor=style.PAPER, lw=1, zorder=0,
                  alpha=0.9)  # fmt: skip
    pitch.flow(moves["start_x"], moves["start_y"], moves["end_x"], moves["end_y"], bins=bins,
               ax=ax, color=style.INK, arrow_type="same", arrow_length=6, width=2.2,
               headwidth=3, alpha=0.75, zorder=3)  # fmt: skip
    channel = pd.cut(moves["end_y"], [0, *profile.CENTRE_CHANNEL, 68.01],
                     labels=["left", "centre", "right"], include_lowest=True)  # fmt: skip
    share = channel.value_counts(normalize=True)
    ax.set_title(
        f"Progression: {share['left']:.0%} left · {share['centre']:.0%} centre · "
        f"{share['right']:.0%} right",
        pad=6,
    )
    ax.text(0.0, -0.03, "Shading: where progressive passes and carries start. Arrows: their "
            "usual direction from each zone.", transform=ax.transAxes, fontsize=7,
            color=style.MUTED, va="top")  # fmt: skip


def draw_losses(ax, ctx: Context) -> None:
    losses = profile.ball_losses(ctx.of("actions"), ctx.of("extra"))
    pitch = style.draw_pitch(ax)
    stats = pitch.bin_statistic_positional(losses["x"], losses["y"], statistic="count",
                                           positional="full", normalize=True)  # fmt: skip
    pitch.heatmap_positional(stats, ax=ax, cmap=shade(ctx.team), edgecolors=style.PAPER, lw=1,
                             zorder=0, alpha=0.9)  # fmt: skip
    pitch.label_heatmap(stats, ax=ax, str_format="{:.0%}", exclude_zeros=True, fontsize=7,
                        color=style.INK, ha="center", va="center", zorder=3)  # fmt: skip
    own = ctx.profile.loc[ctx.team, "losses_own_third"]
    ax.set_title(f"Where they lose the ball: {own:.0%} in their own third", pad=6)


def draw_players(ax, ctx: Context, column: str, title: str) -> None:
    """The team's top 6 players on a 360 count, as horizontal bars."""
    pm = ctx.of("player_match").groupby("player_name")[column].sum().nlargest(6)[::-1]
    colour = style.accent(ctx.team)
    ax.barh([short_name(n) for n in pm.index], pm.to_numpy(), color=colour, height=0.6)
    for i, v in enumerate(pm.to_numpy()):
        ax.text(v, i, f" {v:.0f}", va="center", fontsize=7.5, color=style.INK)
    ax.set_title(title, pad=6, fontsize=10)
    ax.tick_params(labelsize=7.5, length=0)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([])


def progression_page(ctx: Context) -> Figure:
    fig, grid = style.page(
        ctx.team,
        "In possession: progression and losses",
        f"Where {ctx.team} move the ball forward, who breaks the lines, and where they lose it",
        len(ctx.matches),
        ctx.minutes,
    )
    kpis(fig, grid, ctx, ["progressive_passes_per_poss", "line_breaking_share",
                          "between_lines_share", "losses_per_100"])  # fmt: skip
    draw_progression(fig.add_subplot(grid[3:8, 0:6]), ctx)
    draw_losses(fig.add_subplot(grid[3:8, 6:12]), ctx)
    draw_players(fig.add_subplot(grid[9:12, 1:5]), ctx, "line_breaking_passes",
                 "Line-breaking passes (360)")  # fmt: skip
    draw_players(fig.add_subplot(grid[9:12, 7:11]), ctx, "receipts_between_lines",
                 "Receptions between the lines (360)")  # fmt: skip
    return fig
