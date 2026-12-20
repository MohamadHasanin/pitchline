"""The tournament scouting report's own pages: the cover (the best of each position and the
shortlist), the method (positions, roles and rules), and the lists (the most significant
players, and the two kinds of ones to watch). The shortlist's full profiles follow them
(player_pages.py).
"""

import textwrap

import pandas as pd
from matplotlib.figure import Figure

from pitchline.reports import engine, player_findings, positions, style, templates
from pitchline.reports.players import MIN_PROFILED, MIN_RANKED, Players

LABEL = "Euro 2024 scouting"
COLOUR = style.INK  # the report is about no one team
SHORTLIST_WATCH = 3  # from each watch list, besides the best of each position
BREAKOUTS_SHOWN = 15
# the most significant players: at most three positions of 5 players fit on a page
SIGNIFICANT_PAGES = (
    (positions.GK, positions.CB, positions.FB),
    (positions.CM, positions.AM),
    (positions.WG, positions.ST),
)


def page(title: str, subtitle: str, matches: int, minutes: float) -> tuple:
    return style.page(LABEL, title, subtitle, matches, minutes, colour=COLOUR)


def shortlist(players: Players) -> pd.DataFrame:
    """Who gets a full profile: the best ranked player of each position, then the top 3 of
    each watch list not already chosen, with the reason each is on it."""
    picked: dict[str, str] = {}
    best = player_findings.most_significant(players, n=1)
    for name, row in best.iterrows():
        picked[name] = f"Best {row['family'].lower()}"
    for reason, table in (("One to watch", player_findings.ones_to_watch(players)),
                          ("Breakout", player_findings.breakouts(players))):  # fmt: skip
        fresh = [n for n in table.index if n not in picked][:SHORTLIST_WATCH]
        picked.update({n: reason for n in fresh})
    out = players.table.loc[list(picked)].copy()
    out["reason"] = list(picked.values())
    return out


def traits(players: Players, name: str, n: int = 3) -> str:
    """What he stands out for, in a few words each."""
    read = player_findings.scout(players, name)
    cat = player_findings.catalogue(players.table.loc[name, "family"])
    words = [player_findings.trait(f, cat, good=True) for f in read.strengths[:n]]
    return ", ".join(words) if words else "no single standout: an all-round profile"


# --- rows of players


# column x positions (share of the page width): with or without a position column
COLUMNS = {"rank": 0.05, "player": 0.07, "team": 0.235, "role": 0.32, "minutes": 0.5,
           "overall": 0.56, "traits": 0.67}  # fmt: skip
COLUMNS_WITH_POSITION = {"rank": 0.05, "player": 0.07, "team": 0.21, "position": 0.29,
                         "role": 0.39, "minutes": 0.57, "overall": 0.615,
                         "traits": 0.71}  # fmt: skip
TITLES = {"rank": "#", "player": "Player", "team": "Team", "position": "Position",
          "role": "Profile (fit)", "minutes": "Minutes", "overall": "Overall",
          "traits": "Stands out for"}  # fmt: skip


def player_rows(fig: Figure, players: Players, rows: pd.DataFrame, top: float, step: float,
                family: bool = False) -> float:  # fmt: skip
    """One line per player from `top` down: rank, name, team, (position,) profile (fit),
    minutes, an overall-score bar in his team's colour, and what he stands out for. Returns
    the y below the last line."""
    x = COLUMNS_WITH_POSITION if family else COLUMNS
    y = top
    for key, title in TITLES.items():
        if key in x:
            fig.text(x[key], y, title, fontsize=7, color=style.MUTED, weight="semibold",
                     va="top")  # fmt: skip
    y -= step * 0.8
    width = 52 if family else 62
    for i, (name, row) in enumerate(rows.iterrows(), start=1):
        colour = style.accent(row["team"])
        fig.text(x["rank"], y, f"{i}", fontsize=8, weight="bold", color=colour, va="top")
        fig.text(x["player"], y, name, fontsize=8, weight="semibold", va="top")
        fig.text(x["team"], y, row["team"], fontsize=7.5, va="top")
        if family:
            fig.text(x["position"], y, row["family"], fontsize=7.5, va="top")
        fig.text(x["role"], y, f"{row['profile']} ({row['profile_fit']:.0f})", fontsize=7.5,
                 va="top")  # fmt: skip
        minutes = f"{row['minutes']:.0f}" + ("*" if row["minutes"] < MIN_RANKED else "")
        fig.text(x["minutes"], y, minutes, fontsize=7.5, va="top")
        bar = fig.add_axes((x["overall"], y - step * 0.55, 0.07, step * 0.5))
        bar.barh([0], [100], color=style.FAINT, height=1)
        bar.barh([0], [row["overall"]], color=colour, height=1)
        bar.text(104, 0, f"{row['overall']:.0f}", va="center", fontsize=7, color=style.INK)
        bar.set_xlim(0, 125)
        bar.set_axis_off()
        fig.text(x["traits"], y, textwrap.fill(traits(players, name), width), fontsize=7,
                 va="top", color=style.MUTED)  # fmt: skip
        y -= step
    return y


# --- cover and method


def cover_page(players: Players, matches: int, minutes: float) -> Figure:
    t = players.table
    fig, grid = page("Euro 2024: scouting report",
                     "Every player with 180+ minutes, profiled against his position: who "
                     "stood out, who to watch, and full profiles of a shortlist", matches,
                     minutes)  # fmt: skip
    tiles = [(f"{len(t)}", f"players profiled ({MIN_PROFILED:.0f}+ minutes)"),
             (f"{int(t['ranked'].sum())}", f"ranked ({MIN_RANKED:.0f}+ minutes)"),
             (f"{len(positions.FAMILIES)}", "position families"),
             (f"{len(templates.ROLES)}", "playing roles, the profiles")]  # fmt: skip
    for i, (value, label) in enumerate(tiles):
        style.kpi(fig.add_subplot(grid[0:2, i * 3 : (i + 1) * 3]), value, label, COLOUR)
    fig.text(0.05, 0.69, "The best of each position", fontsize=12, weight="bold", va="top")
    best = player_findings.most_significant(players, n=1)
    bottom = player_rows(fig, players, best, top=0.645, step=0.045, family=True)
    short = shortlist(players)
    y = bottom - 0.03
    fig.text(0.05, y, f"The shortlist: full profiles of {len(short)} players follow: the "
             "best of each position above, and", fontsize=11, weight="bold", va="top")  # fmt: skip
    plural = {"One to watch": "Ones to watch", "Breakout": "Breakouts"}
    x = 0.05
    for reason, rows in short.groupby("reason", sort=False):
        if reason in plural:
            names = ", ".join(f"{n} ({r['team']})" for n, r in rows.iterrows())
            fig.text(x, y - 0.035, f"{plural[reason]}: " + textwrap.fill(names, 70),
                     fontsize=8, va="top")  # fmt: skip
            x += 0.46
    fig.text(0.05, 0.11, "* under 270 minutes: profiled, but a small sample. Overall score: "
             "his average percentile among his position on the quality measures of its "
             "template (more is better).", fontsize=7, color=style.MUTED, va="top")  # fmt: skip
    return fig


def method_page(players: Players, matches: int, minutes: float) -> Figure:
    t = players.table
    fig, _ = page("How to read this report", "Positions, playing roles and the rules behind "
                  "every number", matches, minutes)  # fmt: skip
    y = 0.84
    fig.text(0.05, y, "Positions and their roles", fontsize=11, weight="bold", va="top")
    y -= 0.035
    for family in positions.FAMILIES:
        members = t[t["family"] == family]
        fig.text(0.05, y, family, fontsize=8.5, weight="bold", va="top")
        fig.text(0.05, y - 0.02, f"{len(members)} profiled · {int(members['ranked'].sum())} "
                 f"ranked · {len(templates.TEMPLATES[family])} metrics", fontsize=7,
                 color=style.MUTED, va="top")  # fmt: skip
        for role in templates.roles(family):
            labels = [engine.lower(templates.METRICS[k][0]) for k, w in
                      sorted(role.weights.items(), key=lambda kv: -kv[1]) if w >= 2]  # fmt: skip
            fig.text(0.19, y, f"{role.name}", fontsize=7.5, weight="semibold", va="top")
            text = textwrap.fill(f"{role.summary}: {', '.join(labels)}", 80)
            fig.text(0.33, y, text, fontsize=6.8, va="top", color=style.INK)
            y -= 0.006 + 0.0145 * (text.count("\n") + 1)
        y -= 0.008
    rules = [
        ("Who is in it", f"Every player with {MIN_PROFILED:.0f}+ minutes ({len(t)}). Rankings "
         f"and lists use those with {MIN_RANKED:.0f}+; the others are profiled but marked as "
         "a small sample."),
        ("Position", "The position he played most minutes in, from the lineups; its family is "
         "the pool he is compared with. Defensive and central midfielders share one."),
        ("Metrics", "Per 90 minutes, possession-adjusted where possible (as if every match had "
         "been 50/50). Success rates need 5 attempts. 360: from StatsBomb's freeze frames, "
         "which show only the players in the camera's view; they need 50 framed events."),
        ("Percentiles", "Within his position, turned so more is better on quality measures "
         "(few ball losses score high). Measures of style, such as long balls, are plain."),
        ("Profile", "His fit for each role: the weighted average of his percentiles on the "
         "role's metrics (weights 1-3). His profile is the role he fits best."),
        ("Overall", "His average percentile on the quality measures of his position."),
        ("Similar", "Cosine similarity of z-scores within the position: the shape of the "
         "profile, not its volume, so a starter and a substitute can match."),
        ("Ones to watch", "Top 10% of the position on a team out before the semi-finals."),
        ("Breakouts", "Top quarter of the position in only 180-450 minutes, not already a one "
         "to watch: promising on a small sample."),
    ]  # fmt: skip
    y = 0.84
    fig.text(0.7, y, "The rules", fontsize=11, weight="bold", va="top")
    y -= 0.04
    for title, text in rules:
        fig.text(0.7, y, title, fontsize=8, weight="bold", va="top")
        body = textwrap.fill(text, 52)
        fig.text(0.7, y - 0.02, body, fontsize=7, va="top", color=style.INK)
        y -= 0.025 + 0.016 * (body.count("\n") + 1)
    return fig


# --- lists


def significant_pages(players: Players, matches: int, minutes: float) -> list[Figure]:
    top = player_findings.most_significant(players)
    figs = []
    for i, families in enumerate(SIGNIFICANT_PAGES, start=1):
        fig, _ = page(f"The most significant players ({i} of {len(SIGNIFICANT_PAGES)})",
                      "The top 5 of each position by overall score, among players with 270+ "
                      "minutes", matches, minutes)  # fmt: skip
        y = 0.84
        for family in families:
            fig.text(0.05, y, family, fontsize=11, weight="bold", va="top")
            rows = top[top["family"] == family]
            y = player_rows(fig, players, rows, top=y - 0.03, step=0.03) - 0.02
        figs.append(fig)
    return figs


def watch_pages(players: Players, matches: int, minutes: float) -> list[Figure]:
    outside = player_findings.ones_to_watch(players)
    fig1, _ = page("Ones to watch", "The top 10% of each position on a team that went out "
                   "before the semi-finals", matches, minutes)  # fmt: skip
    player_rows(fig1, players, outside, top=0.84, step=0.04, family=True)
    breakouts = player_findings.breakouts(players)
    fig2, _ = page("Breakouts", f"The top quarter of each position in only 180-450 minutes: "
                   f"promising on a small sample (the best {BREAKOUTS_SHOWN} of "
                   f"{len(breakouts)})", matches, minutes)  # fmt: skip
    player_rows(fig2, players, breakouts.head(BREAKOUTS_SHOWN), top=0.84, step=0.04,
                family=True)  # fmt: skip
    fig2.text(0.05, 0.1, "* under 270 minutes: a small sample.", fontsize=7, color=style.MUTED)
    return [fig1, fig2]
