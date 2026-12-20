"""The player profiles of the scouting reports: every player with 180+ minutes (player_totals'
floor), compared within his position family on its template (templates.py).

For each player: his family, primary position and the share of his minutes there; his
template metrics and their percentiles in the family; his fit for each of the family's
roles and the best one, his profile; an overall score (the average of his percentiles on
the template's quality measures, not those of style); and whether he has enough minutes
(270) to be ranked. Players with 180-270 minutes are profiled but flagged as a small
sample, as the plan asks.

Success rates (save %, take-on success, aerial and long-ball rates, npxG per shot) need at
least MIN_ATTEMPTS attempts: one take-on out of one is not "100%".
"""

import difflib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from pitchline.reports import data, engine, positions, templates

MIN_PROFILED = 180.0  # player_totals' floor: who gets a profile at all
MIN_RANKED = 270.0  # minutes to be ranked; 180-270 is profiled but flagged
MIN_ATTEMPTS = 5
SIMILAR = 5
# rate -> what counts as its attempts
ATTEMPTS = {
    "save_pct": lambda t: t["saves"] + t["goals_conceded"],
    "take_on_success": lambda t: t["take_ons"],
    "aerial_win_rate": lambda t: t["aerials_won"] + t["aerials_lost"],
    "long_ball_completion": lambda t: t["long_balls"],
    "npxg_per_shot": lambda t: t["shots"],
}


@dataclass
class Players:
    """Everyone profiled: `table` holds one row per player (by name) with who he is, his
    scores and role fits; `pools` each family's template metrics, and `percentiles` the
    same, oriented so more is better (0-100); `values` every metric of every player (for
    figures outside the template, such as space on receiving)."""

    table: pd.DataFrame
    pools: dict[str, pd.DataFrame]
    percentiles: dict[str, pd.DataFrame]
    values: pd.DataFrame

    def pool_of(self, name: str) -> pd.DataFrame:
        return self.pools[self.table.loc[name, "family"]]


def metrics(totals: pd.DataFrame) -> pd.DataFrame:
    """player_totals with the derived metrics, and rates on too few attempts left missing."""
    t = totals.copy()
    for key, formula in templates.DERIVED.items():
        t[key] = formula(t)
    for key, attempts in ATTEMPTS.items():
        t[key] = t[key].where(attempts(t) >= MIN_ATTEMPTS)
    return t


def role_fits(pct: pd.DataFrame, family: str) -> pd.DataFrame:
    """Each player's fit (0-100) for each of the family's roles: the weighted average of his
    oriented percentiles on the role's metrics, over those he has a value for."""
    fits = {}
    for role in templates.roles(family):
        weights = pd.Series(role.weights, dtype=float)
        values = pct[weights.index]
        weight_present = values.notna().mul(weights).sum(axis=1)
        fits[role.name] = values.mul(weights).sum(axis=1) / weight_present.replace(0, np.nan)
    return pd.DataFrame(fits)


def build(totals: pd.DataFrame | None = None, played: pd.DataFrame | None = None) -> Players:
    """Profile every player in player_totals; `totals` and `played` (player_match) default
    to the gold tables."""
    totals = metrics(data.gold("player_totals") if totals is None else totals)
    played = data.gold("player_match") if played is None else played
    where = positions.primary_positions(played)
    totals = totals.join(where, on="player_id").set_index("player_name")
    assert totals.index.is_unique, "player names label the pools: they must be unique"
    rows, pools, pcts = [], {}, {}
    for family in positions.FAMILIES:
        members = totals[totals["family"] == family]
        measures = templates.measures(family)
        pool = members[[m.key for m in measures]]
        pct = engine.oriented(pool, measures) * 100
        fits = role_fits(pct, family)
        quality = [m.key for m in measures if m.better is not None]  # style isn't better or worse
        pools[family], pcts[family] = pool, pct
        rows.append(
            pd.DataFrame(
                {
                    "player_id": members["player_id"],
                    "team": members["team_name"],
                    "family": family,
                    "position": members["position"],
                    "position_share": members["share"],
                    "matches": members["matches"],
                    "minutes": members["minutes"],
                    "ranked": members["minutes"] >= MIN_RANKED,
                    "overall": pct[quality].mean(axis=1),  # missing ones skipped
                    "profile": fits.idxmax(axis=1),
                    "profile_fit": fits.max(axis=1),
                }
            ).join(fits)
        )
    table = pd.concat(rows)
    table.index.name = "player"
    return Players(table=table, pools=pools, percentiles=pcts, values=totals)


def similar(players: Players, name: str, n: int = SIMILAR) -> pd.Series:
    """The n players of the same family whose template profile is closest in shape: cosine
    similarity of z-scores within the family (a missing value counts as the family's
    average), so a starter and a rotation player with the same style still match."""
    pool = players.pool_of(name)
    z = (pool - pool.mean()) / pool.std().replace(0, 1)
    z = z.fillna(0.0)
    scores = pd.Series(cosine_similarity(z.loc[[name]], z)[0], index=z.index)
    return scores.drop(name).nlargest(n)


def matching(names: list[str], words: list[str], whole: bool) -> list[str]:
    """The names where every typed word is a whole word of the name, or starts one."""

    def fits(name: str) -> bool:
        parts = data.plain(name).split()
        return all(any(p == w if whole else p.startswith(w) for p in parts) for w in words)

    return [n for n in names if fits(n)]


def find(players: Players, query: str) -> str:
    """The profiled player a name refers to, typed in any case and with or without accents:
    the exact name; else the one player with every typed word as a whole word of his name
    ("simon" for Unai Simón, not Xavi Simons); else the one whose words they start ("unai
    sim"). Several matches, a player under 180 minutes, or none: an error saying so, with the
    names to choose from."""
    wanted = data.plain(query)
    names = list(players.table.index)
    exact = [n for n in names if data.plain(n) == wanted]
    if exact:
        return exact[0]
    words = wanted.split()
    for whole in (True, False):
        hits = matching(names, words, whole)
        if len(hits) == 1:
            return hits[0]
        if hits:
            teams = players.table.loc[hits, "team"]
            listed = "; ".join(f"{n} ({t})" for n, t in teams.items())
            raise ValueError(f"{query!r} matches {len(hits)} players: {listed}")
    played = data.gold("player_match").groupby("player_name")["minutes"].sum()
    short = matching(list(played.index), words, whole=False)
    if short:
        n = short[0]
        raise ValueError(f"{n} played {played[n]:.0f} minutes: profiles need "
                         f"{MIN_PROFILED:.0f}")  # fmt: skip
    # suggestions: close to a whole name, or to one word of a name (a typo in a surname)
    keys = {data.plain(n): n for n in names}
    keys.update({w: n for n in names for w in data.plain(n).split() if len(w) > 3})
    close = difflib.get_close_matches(wanted, list(keys), n=5, cutoff=0.75)
    suggested = list(dict.fromkeys(keys[c] for c in close))
    hint = f"; did you mean: {', '.join(suggested)}?" if suggested else ""
    raise ValueError(f"no player called {query!r}{hint}")
