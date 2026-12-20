"""The tournament findings the README leads with (the plan's questions 4 and 5), and their
two figures, rebuilt by `make reports`:

- Q4: did teams that pressed more (lower PPDA) concede fewer goals? With 24 teams it is a
  scatter and a rank correlation, not a claim.
- Q5: how much xG came from set pieces against open play and penalties, and which teams
  scored more or fewer non-penalty goals than their chances were worth?
"""

from pathlib import Path

import pandas as pd

from pitchline.reports import data, profile, style

FIGURES_DIR = Path("reports") / "figures"
PRESSING_FIGURE = "pressing_vs_conceded.png"
FINISHING_FIGURE = "finishing.png"


def pressing(team_match: pd.DataFrame) -> pd.DataFrame:
    """Per team: average PPDA, goals and xG conceded per match."""
    by = team_match.groupby("team_name")
    return pd.DataFrame({"ppda": by["ppda"].mean(), "conceded": by["goals_against"].mean(),
                         "xg_against": by["xg_against"].mean()})  # fmt: skip


def rank_correlation(table: pd.DataFrame, a: str, b: str) -> float:
    """Spearman's rank correlation: Pearson's on the ranks."""
    return table[a].rank().corr(table[b].rank())


def xg_sources(team_match: pd.DataFrame) -> pd.Series:
    """The tournament's xG by source: open play, set pieces, penalties."""
    return (
        team_match[["open_play_xg", "set_piece_xg", "penalty_xg"]]
        .sum()
        .rename(lambda c: c.removesuffix("_xg").replace("_", " "))
    )


def finishing(table: pd.DataFrame | None = None) -> pd.Series:
    """Per team, non-penalty goals minus npxG (own goals have no xG, so they are left out),
    from the team profile."""
    table = profile.profile() if table is None else table
    return table["finishing"].sort_values()


def draw_pressing(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = style.plt.subplots(figsize=(7, 4.6))
    for team, row in table.iterrows():
        ax.scatter(row["ppda"], row["conceded"], s=60, color=style.accent(team),
                   edgecolor=style.PAPER, lw=1, zorder=3)  # fmt: skip
        # a team just to the right would sit on the label: put it on the left instead
        crowded = ((table["ppda"] - row["ppda"]).between(0.01, 1.5)
                   & (table["conceded"] - row["conceded"]).abs().lt(0.1)).any()  # fmt: skip
        ax.annotate(style.TEAM_CODES[team], (row["ppda"], row["conceded"]),
                    xytext=(-5, 2) if crowded else (5, 2), ha="right" if crowded else "left",
                    textcoords="offset points", fontsize=7, color=style.INK)  # fmt: skip
    rho = rank_correlation(table, "ppda", "conceded")
    ax.set_xlabel("PPDA: opponent passes per defensive action (lower: harder press)")
    ax.set_ylabel("Goals conceded per match")
    ax.set_title(f"Pressing and goals conceded: rank correlation {rho:.2f} across 24 teams",
                 fontsize=10)  # fmt: skip
    ax.text(1, -0.16, "Data: StatsBomb open data · UEFA Euro 2024", transform=ax.transAxes,
            ha="right", fontsize=6.5, color=style.MUTED)  # fmt: skip
    return save(fig, path)


def draw_finishing(values: pd.Series, path: Path) -> Path:
    fig, ax = style.plt.subplots(figsize=(7, 5.2))
    codes = [style.TEAM_CODES[t] for t in values.index]
    ax.barh(codes, values, color=[style.accent(t) for t in values.index], height=0.7)
    ax.axvline(0, color=style.MUTED, lw=0.8)
    ax.tick_params(axis="y", labelsize=7, length=0)
    ax.set_xlabel("Non-penalty goals minus npxG over the tournament")
    ax.set_title("Who finished above or below the chances they made", fontsize=10)
    ax.text(1, -0.17, "Data: StatsBomb open data · UEFA Euro 2024", transform=ax.transAxes,
            ha="right", fontsize=6.5, color=style.MUTED)  # fmt: skip
    return save(fig, path)


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight", metadata={"Software": None})
    style.plt.close(fig)
    return path


def main(out: Path = FIGURES_DIR) -> None:
    tm = data.gold("team_match")
    print(draw_pressing(pressing(tm), out / PRESSING_FIGURE))
    print(draw_finishing(finishing(), out / FINISHING_FIGURE))


if __name__ == "__main__":
    main()
