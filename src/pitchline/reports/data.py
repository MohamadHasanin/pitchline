"""What every report page needs besides the gold tables: the team asked for by name, how much
of the tournament it covers, and the score at any moment (game state). The penalty shootout
(period 5) is left out everywhere, as in the gold tables."""

import json
import unicodedata

import pandas as pd

from pitchline.adapters.statsbomb import LINEUPS_DIR, MATCHES_FILE, SILVER_DIR
from pitchline.gold.run import GOLD_DIR

SHOOTOUT = 5


def gold(table: str) -> pd.DataFrame:
    """A gold table, e.g. gold("team_match")."""
    return pd.read_parquet(GOLD_DIR / f"{table}.parquet")


def teams() -> pd.Series:
    """Every team's name, by team id."""
    lineups = pd.read_parquet(LINEUPS_DIR, columns=["team_id", "team_name"]).drop_duplicates()
    return lineups.set_index("team_id")["team_name"].sort_values()


def plain(text: str) -> str:
    """Text to match names on: no accents, lower case, single spaces ("Simón" -> "simon")."""
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(folded.casefold().replace("_", " ").split())


def find_team(name: str) -> tuple[str, str]:
    """(team id, name as in the data) for a name given in any case, with underscores for
    spaces if need be (e.g. "czech_republic", for the command line); an unknown name lists
    the valid ones."""
    names = teams()
    found = names[names.str.casefold() == name.replace("_", " ").strip().casefold()]
    if found.empty:
        raise ValueError(f"no team called {name!r}; choose one of: {', '.join(names)}")
    return found.index[0], found.iloc[0]


def matches(team_id: str) -> pd.DataFrame:
    """The team's matches in date order: opponent, stage, and both sides' starting formations,
    seen from the team's side."""
    table = pd.read_parquet(MATCHES_FILE)
    sides = []
    for us, them in (("home", "away"), ("away", "home")):
        mine = table[table[f"{us}_team_id"] == team_id]
        sides.append(
            pd.DataFrame(
                {
                    "match_id": mine["match_id"],
                    "match_date": mine["match_date"],
                    "stage": mine["stage"],
                    "is_home": us == "home",
                    "opponent_id": mine[f"{them}_team_id"],
                    "formation": mine[f"{us}_formation"],
                    "opponent_formation": mine[f"{them}_formation"],
                }
            )
        )
    both = pd.concat(sides).sort_values("match_date").reset_index(drop=True)
    both["opponent"] = both["opponent_id"].map(teams())
    return both


def events() -> pd.DataFrame:
    """Silver events without the shootout."""
    table = pd.read_parquet(SILVER_DIR)
    return table[table["period"] < SHOOTOUT]


def minutes_played(match_ids) -> float:
    """Minutes of play in these matches, stoppage and extra time included."""
    play = events()
    play = play[play["match_id"].isin(set(match_ids))]
    return play.groupby(["match_id", "period"])["timestamp_s"].max().sum() / 60


def goals(play: pd.DataFrame) -> pd.DataFrame:
    """Every goal from these events: match, when, and the team it counts for. An own goal is
    filed under the player's own team, so it counts for the other one."""
    result = play["extra"].map(lambda s: json.loads(s).get("result"))
    shots = (play["event_type"] == "shot") & result.isin(["goal", "own_goal"])
    scored = play[shots].assign(own=result[shots] == "own_goal")
    sides = pd.read_parquet(MATCHES_FILE)[["match_id", "home_team_id", "away_team_id"]]
    scored = scored.merge(sides, on="match_id")
    other = scored["home_team_id"].where(scored["team_id"] != scored["home_team_id"],
                                         scored["away_team_id"])  # fmt: skip
    scored["for_team_id"] = other.where(scored["own"], scored["team_id"])
    return scored[["match_id", "period", "timestamp_s", "for_team_id"]].reset_index(drop=True)


def game_state(moments: pd.DataFrame, scored: pd.DataFrame) -> pd.Series:
    """'leading', 'level' or 'trailing' for each moment (match_id, team_id, period,
    timestamp_s), from the goals scored strictly before it: a goal's own shot is taken at the
    score before it."""
    m = moments[["match_id", "team_id", "period", "timestamp_s"]].reset_index()
    pairs = m.merge(scored, on="match_id", suffixes=("", "_goal"))
    before = (pairs["period_goal"] < pairs["period"]) | (
        (pairs["period_goal"] == pairs["period"])
        & (pairs["timestamp_s_goal"] < pairs["timestamp_s"])
    )
    pairs = pairs[before]
    mine = (pairs["for_team_id"] == pairs["team_id"]).groupby(pairs["index"]).sum()
    theirs = (pairs["for_team_id"] != pairs["team_id"]).groupby(pairs["index"]).sum()
    margin = mine.sub(theirs, fill_value=0).reindex(m["index"], fill_value=0)
    state = pd.Series("level", index=moments.index)
    state[margin.to_numpy() > 0] = "leading"
    state[margin.to_numpy() < 0] = "trailing"
    return state


def state_minutes(play: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Minutes each team spent leading, level and trailing in each match: one row per
    (match_id, team_id, state), from the period lengths in `play` and the goals in `scored`."""
    lengths = play.groupby(["match_id", "period"])["timestamp_s"].max()
    sides = play.groupby("match_id")["team_id"].unique()
    rows = []
    for match_id, team_ids in sides.items():
        goals_in = scored[scored["match_id"] == match_id]
        for period, length in lengths[match_id].items():
            # the period, cut at each goal in it; each piece is played at the score so far
            cuts = sorted(goals_in.loc[goals_in["period"] == period, "timestamp_s"])
            for start, end in zip([0.0, *cuts], [*cuts, length], strict=True):
                before = goals_in[
                    (goals_in["period"] < period)
                    | ((goals_in["period"] == period) & (goals_in["timestamp_s"] <= start))
                ]
                for team_id in team_ids:
                    margin = (before["for_team_id"] == team_id).sum() * 2 - len(before)
                    state = "leading" if margin > 0 else "trailing" if margin < 0 else "level"
                    rows.append((match_id, team_id, state, (end - start) / 60))
    table = pd.DataFrame(rows, columns=["match_id", "team_id", "state", "minutes"])
    return table.groupby(["match_id", "team_id", "state"], as_index=False)["minutes"].sum()
