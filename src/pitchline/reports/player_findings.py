"""The scouting findings: what the shared engine says about a player against his position
family, and the lists of the scouting report.

For one player: a verdict on every template metric (the full profile), his headline
findings, 3 strengths and 2 weaknesses, a sentence on his role (his profile and the fit
for the others) and a one-line summary. Texts speak to a club considering the player.

The lists: the most significant players (the top 5 of each family by overall score, ranked
players only), and two kinds of players to watch: the top 10% of their family on a team
that went out before the semi-finals, and breakouts, the top quarter of their family in
only 180-450 minutes who aren't on the first list (a small sample: promising, not proven).
"""

from dataclasses import dataclass

import pandas as pd

from pitchline.reports import data, engine, positions, templates
from pitchline.reports.engine import Finding
from pitchline.reports.players import Players

STRENGTHS, WEAKNESSES = 3, 2
TOP = 5  # most significant per family
WATCH_TOP = 0.10  # ones to watch: top 10% of the family
BREAKOUT_TOP = 0.25
BREAKOUT_MINUTES = (180.0, 450.0)
POOLS = {
    positions.GK: "keepers", positions.CB: "centre-backs", positions.FB: "full-backs",
    positions.CM: "central midfielders", positions.AM: "attacking midfielders",
    positions.WG: "wingers", positions.ST: "strikers",
}  # fmt: skip

# metric -> (high headline, its note, low headline, its note); {player}, {value}, {rank}
# (e.g. "the 2nd highest of 58") and {pool} (e.g. "centre-backs") are filled in
TEXTS = {
    "save_pct": (
        "{player} stops shots: {value} of shots on target saved, {rank} {pool}.",
        "A reliable last line: he saves what a keeper should.",
        "{player} lets shots in: {value} saved, {rank} {pool}.",
        "Shot-stopping is a doubt: look at the shots behind the number before signing."),
    "saves_p90": (
        "{player} is kept busy: {value} saves per 90, {rank} {pool}.",
        "Used to a heavy workload behind a defence under pressure.",
        "{player} faces few shots: {value} saves per 90, {rank} {pool}.",
        "Little shot-stopping to judge him on: his defence protected him."),
    "goals_conceded_p90": (
        "{player} concedes a lot: {value} goals per 90, {rank} {pool}.",
        "Partly his defence: weigh it against his save rate.",
        "{player} concedes little: {value} goals per 90, {rank} {pool}.",
        "Behind a solid defence; his saves still need checking."),
    "claims_punches_p90": (
        "{player} commands his box: {value} claims and punches per 90, {rank} {pool}.",
        "Comes for crosses: an asset against teams that cross.",
        "{player} stays on his line: {value} claims and punches per 90, {rank} {pool}.",
        "Leaves crosses to his defenders: needs a strong back line in the air."),
    "pick_ups_p90": (
        "{player} gathers a lot: {value} pick-ups per 90, {rank} {pool}.",
        "Collects through balls and loose balls: suits a high line.",
        "{player} rarely collects: {value} pick-ups per 90, {rank} {pool}.",
        "Not a sweeper: suits a deeper defence."),
    "passes_completed_padj_p90": (
        "{player} sees a lot of the ball: {value} passes completed per 90, {rank} {pool}.",
        "A hub of his team's possession.",
        "{player} is rarely on the ball: {value} passes completed per 90, {rank} {pool}.",
        "Plays his part off the ball: don't sign him to build attacks."),
    "pass_completion": (
        "{player} is secure in possession: {value} of passes completed, {rank} {pool}.",
        "Rarely gives the ball away.",
        "{player} is loose in possession: {value} of passes completed, {rank} {pool}.",
        "Risky or rushed passing: check whether it comes from ambition or error."),
    "progressive_passes_padj_p90": (
        "{player} moves the ball forward: {value} progressive passes per 90, {rank} {pool}.",
        "Progresses play with his passing.",
        "{player} rarely passes forward: {value} progressive passes per 90, {rank} {pool}.",
        "Keeps it simple: someone else has to progress the ball."),
    "passes_into_final_third_padj_p90": (
        "{player} feeds the final third: {value} passes into it per 90, {rank} {pool}.",
        "Gets the ball to the attackers.",
        "{player} seldom passes into the final third: {value} per 90, {rank} {pool}.",
        "Plays short and safe in the first two thirds."),
    "long_balls_p90": (
        "{player} goes long often: {value} long balls per 90, {rank} {pool}.",
        "A direct option: switches and balls over the top.",
        "{player} rarely goes long: {value} long balls per 90, {rank} {pool}.",
        "A short passer: suits a patient build-up."),
    "long_balls_completed_p90": (
        "{player} lands long balls: {value} completed per 90, {rank} {pool}.",
        "Has the range to switch play or find a runner.",
        "{player} completes few long balls: {value} per 90, {rank} {pool}.",
        "Limited range: not the one to play past a press."),
    "long_ball_completion": (
        "{player} is accurate long: {value} of long balls completed, {rank} {pool}.",
        "Long passing a plan can rely on.",
        "{player} is wayward long: {value} of long balls completed, {rank} {pool}.",
        "His long balls are hopeful: keep his passing short."),
    "line_breaking_share": (
        "{player} breaks lines: {value} of his passes, {rank} {pool} (360).",
        "Plays through opponents, not round them.",
        "{player} rarely breaks lines: {value} of his passes, {rank} {pool} (360).",
        "Passes in front of opponents: needs runners to progress."),
    "opponents_bypassed_per_pass": (
        "{player}'s passes cut through: {value} opponents bypassed per pass, {rank} {pool} "
        "(360).",
        "Each pass takes opponents out of the game.",
        "{player}'s passes bypass few: {value} opponents per pass, {rank} {pool} (360).",
        "Safe circulation rather than penetration."),
    "xg_buildup_p90": (
        "{player} builds the moves that end in shots: {value} xG buildup per 90, {rank} "
        "{pool}.",
        "Involved early in his team's dangerous moves.",
        "{player} is seldom in the build-up of chances: {value} xG buildup per 90, {rank} "
        "{pool}.",
        "Contributes little to the moves that create chances."),
    "ball_losses_p90": (
        "{player} loses the ball often: {value} times per 90, {rank} {pool}.",
        "Needs protecting in risky areas, or a team that accepts the trade-off.",
        "{player} keeps the ball: {value} losses per 90, {rank} {pool}.",
        "Press-resistant: safe to play through."),
    "progressive_carries_padj_p90": (
        "{player} carries the ball forward: {value} progressive carries per 90, {rank} "
        "{pool}.",
        "Breaks pressure and gains ground on the ball.",
        "{player} rarely carries forward: {value} progressive carries per 90, {rank} {pool}.",
        "Moves the ball on rather than running with it."),
    "opponents_bypassed_per_carry": (
        "{player}'s carries beat players: {value} opponents bypassed per carry, {rank} "
        "{pool} (360).",
        "Can take opponents out of the game on his own.",
        "{player}'s carries beat few: {value} opponents per carry, {rank} {pool} (360).",
        "Carries into space rather than past players."),
    "take_ons_completed_padj_p90": (
        "{player} beats his man: {value} take-ons completed per 90, {rank} {pool}.",
        "A one-v-one weapon.",
        "{player} rarely beats his man: {value} take-ons completed per 90, {rank} {pool}.",
        "Not a dribbler: needs combinations to get past defenders."),
    "take_on_success": (
        "{player} dribbles efficiently: {value} of take-ons succeed, {rank} {pool}.",
        "His dribbles are a good bet.",
        "{player} loses many dribbles: {value} of take-ons succeed, {rank} {pool}.",
        "Dribbling is a gamble: keep it to the final third."),
    "carry_distance_p90": (
        "{player} covers ground with the ball: {value} m carried per 90, {rank} {pool}.",
        "Drives his team up the pitch.",
        "{player} carries little: {value} m per 90, {rank} {pool}.",
        "A one- and two-touch player."),
    "between_lines_share": (
        "{player} finds the pockets: {value} of receptions between the lines, {rank} "
        "{pool} (360).",
        "Receives where it hurts opponents.",
        "{player} rarely receives between the lines: {value} of receptions, {rank} {pool} "
        "(360).",
        "Receives in front of the block: not a pocket player."),
    "under_pressure_share": (
        "{player} receives under pressure: {value} of receptions with an opponent within "
        "3 m, {rank} {pool} (360).",
        "Used to tight spaces: copes with a press.",
        "{player} usually receives in space: {value} under pressure, {rank} {pool} (360).",
        "Untested in tight spaces: check how he copes with a press."),
    "fouls_won_p90": (
        "{player} draws fouls: {value} per 90, {rank} {pool}.",
        "Wins free kicks and relieves pressure.",
        "{player} rarely draws fouls: {value} per 90, {rank} {pool}.",
        "Doesn't use his body to win free kicks."),
    "key_passes_p90": (
        "{player} creates chances: {value} key passes per 90, {rank} {pool}.",
        "Sets up shots regularly.",
        "{player} creates few chances: {value} key passes per 90, {rank} {pool}.",
        "Not a source of chances."),
    "xa_p90": (
        "{player} creates good chances: {value} xA per 90, {rank} {pool}.",
        "The chances he makes are good ones.",
        "{player}'s passes rarely make good chances: {value} xA per 90, {rank} {pool}.",
        "Little end product in his passing."),
    "passes_into_box_padj_p90": (
        "{player} finds the box: {value} passes into it per 90, {rank} {pool}.",
        "Supplies the strikers.",
        "{player} rarely passes into the box: {value} per 90, {rank} {pool}.",
        "The supply has to come from elsewhere."),
    "crosses_completed_p90": (
        "{player} delivers: {value} completed crosses per 90, {rank} {pool}.",
        "A crossing outlet for a team with a target forward.",
        "{player} rarely completes a cross: {value} per 90, {rank} {pool}.",
        "Not the one to supply a target forward."),
    "xt_padj_p90": (
        "{player} adds threat: {value} xT per 90, {rank} {pool}.",
        "Moves the ball into dangerous areas.",
        "{player} adds little threat: {value} xT per 90, {rank} {pool}.",
        "The ball moves, but not into danger."),
    "xg_chain_p90": (
        "{player} is part of the dangerous moves: {value} xG chain per 90, {rank} {pool}.",
        "Involved whenever his team creates.",
        "{player} is outside the dangerous moves: {value} xG chain per 90, {rank} {pool}.",
        "Rarely involved when his team creates."),
    "npxg_padj_p90": (
        "{player} gets chances: {value} non-penalty xG per 90, {rank} {pool}.",
        "Finds shooting positions.",
        "{player} gets few chances: {value} non-penalty xG per 90, {rank} {pool}.",
        "Little threat of his own."),
    "shots_padj_p90": (
        "{player} shoots often: {value} shots per 90, {rank} {pool}.",
        "Always looking for goal.",
        "{player} rarely shoots: {value} shots per 90, {rank} {pool}.",
        "Looks to pass rather than shoot."),
    "npxg_per_shot": (
        "{player} shoots from good positions: {value} xG per shot, {rank} {pool}.",
        "Picks his moments and gets close.",
        "{player} shoots from poor positions: {value} xG per shot, {rank} {pool}.",
        "Low-percentage shooting: work on his shot selection."),
    "np_goals_minus_xg": (
        "{player} finished above expectation: {value} goals over xG, {rank} {pool}.",
        "Clinical at the tournament; a small sample, so don't pay for it alone.",
        "{player} finished below expectation: {value} goals against xG, {rank} {pool}.",
        "Wasteful at the tournament; a small sample, so it may turn."),
    "touches_in_box_padj_p90": (
        "{player} lives in the box: {value} touches in it per 90, {rank} {pool}.",
        "Always in the danger zone.",
        "{player} is rarely in the box: {value} touches in it per 90, {rank} {pool}.",
        "Works outside the box."),
    "tackles_padj_p90": (
        "{player} tackles a lot: {value} per 90, {rank} {pool}.",
        "A front-foot defender who wins the ball back.",
        "{player} rarely tackles: {value} per 90, {rank} {pool}.",
        "Defends by position rather than challenge."),
    "interceptions_padj_p90": (
        "{player} reads the game: {value} interceptions per 90, {rank} {pool}.",
        "Cuts out passes before they arrive.",
        "{player} intercepts little: {value} per 90, {rank} {pool}.",
        "Not an anticipator."),
    "clearances_padj_p90": (
        "{player} clears his lines: {value} clearances per 90, {rank} {pool}.",
        "Dominant in his own box.",
        "{player} clears little: {value} per 90, {rank} {pool}.",
        "Defends higher up, or beside a dominant partner."),
    "recoveries_padj_p90": (
        "{player} wins loose balls: {value} recoveries per 90, {rank} {pool}.",
        "Always around the second ball.",
        "{player} wins few loose balls: {value} recoveries per 90, {rank} {pool}.",
        "Not a second-ball winner."),
    "defensive_vaep_p90": (
        "{player}'s defending prevents goals: {value} defensive VAEP per 90, {rank} {pool}.",
        "His defensive actions lower the chance of conceding.",
        "{player}'s defending adds little: {value} defensive VAEP per 90, {rank} {pool}.",
        "A limited defensive contribution."),
    "pressures_padj_p90": (
        "{player} presses relentlessly: {value} pressures per 90, {rank} {pool}.",
        "Fits a pressing team.",
        "{player} rarely presses: {value} pressures per 90, {rank} {pool}.",
        "Won't fit a pressing system without work."),
    "counterpressures_p90": (
        "{player} counter-presses: {value} per 90, {rank} {pool}.",
        "Reacts at once when the ball is lost.",
        "{player} rarely counter-presses: {value} per 90, {rank} {pool}.",
        "Slow to react after losing the ball."),
    "aerials_won_padj_p90": (
        "{player} wins in the air: {value} aerial duels won per 90, {rank} {pool}.",
        "An aerial presence at both ends.",
        "{player} wins few aerial duels: {value} per 90, {rank} {pool}.",
        "Not an aerial threat."),
    "aerial_win_rate": (
        "{player} dominates aerial duels: {value} won, {rank} {pool}.",
        "Reliable in the air.",
        "{player} loses aerial duels: {value} won, {rank} {pool}.",
        "A weakness in the air."),
}  # fmt: skip

# metrics that tell the same story: one of each becomes a headline finding
RELATED = (
    {"save_pct", "goals_conceded_p90", "saves_p90"},
    {"passes_completed_padj_p90", "pass_completion"},
    {"progressive_passes_padj_p90", "line_breaking_share", "opponents_bypassed_per_pass"},
    {"long_balls_p90", "long_balls_completed_p90", "long_ball_completion"},
    {"take_ons_completed_padj_p90", "take_on_success"},
    {"progressive_carries_padj_p90", "opponents_bypassed_per_carry", "carry_distance_p90"},
    {"key_passes_p90", "xa_p90", "passes_into_box_padj_p90"},
    {"npxg_padj_p90", "shots_padj_p90", "touches_in_box_padj_p90"},
    {"pressures_padj_p90", "counterpressures_p90"},
    {"aerials_won_padj_p90", "aerial_win_rate"},
)


def catalogue(family: str) -> engine.Catalogue:
    """The scouting catalogue of a family: its template, the texts, ranked among its pool."""
    measures = templates.measures(family)
    return engine.Catalogue(
        measures=measures,
        texts={m.key: TEXTS[m.key] for m in measures},
        name_field="player",
        median_text="{player} is close to the median on {label}: {value}, {rank} {pool}.",
        median_advice="In line with his position.",
        related=RELATED,
        per_group=2,  # at most two headline findings per skill
        fill={"pool": POOLS[family]},
    )


@dataclass(frozen=True)
class Scouting:
    """What the reports say about one player."""

    player: str
    headlines: list[Finding]  # what sets him apart in his family
    strengths: list[Finding]
    weaknesses: list[Finding]
    full_profile: list[Finding]  # a verdict on every template metric
    role: str  # his profile, its fit, and the next best fit
    summary: str  # one line


def quality_side(f: Finding, catalogue: engine.Catalogue) -> float | None:
    """How good the value is, 0 to 1 (more is better), for quality measures; None for
    measures of style."""
    better = catalogue.by_key[f.key].better
    if better is None:
        return None
    return f.percentile if better else 1 - f.percentile


def pick(pool: list[Finding], catalogue: engine.Catalogue, n: int, good: bool) -> list:
    """The n most marked strengths (top quarter on a quality measure) or weaknesses
    (bottom quarter), one per story, most unusual first."""
    picked: list[Finding] = []
    for f in pool:
        q = quality_side(f, catalogue)
        if q is None or (q < 1 - engine.QUARTER if good else q > engine.QUARTER):
            continue
        if len(picked) < n and not any(catalogue.tell_same_story(f, p) for p in picked):
            picked.append(f)
    return picked


def article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def role_sentence(players: Players, name: str) -> str:
    """e.g. 'Profile: deep-lying playmaker (fit 87 of 100): dictates from deep and breaks
    lines. Next best: ball-winner (63).' with a note when he often played elsewhere."""
    row = players.table.loc[name]
    family_roles = {r.name: r for r in templates.roles(row["family"])}
    fits = row[list(family_roles)].astype(float).sort_values(ascending=False)
    best = family_roles[row["profile"]]
    text = (f"Profile: {best.name.lower()} (fit {fits.iloc[0]:.0f} of 100): {best.summary}. "
            f"Next best: {fits.index[1].lower()} ({fits.iloc[1]:.0f}).")  # fmt: skip
    if row["position_share"] < 0.75:
        text += (f" {row['position_share']:.0%} of his minutes were at {row['position'].lower()},"
                 " the rest elsewhere.")  # fmt: skip
    return text


def trait(f: Finding, catalogue: engine.Catalogue, good: bool) -> str:
    """A strength or weakness in a few words: 'key passes', 'few ball losses' (a strength
    on a lower-is-better metric), 'too many ball losses' (a weakness on one)."""
    label = engine.lower(f.label)
    if catalogue.by_key[f.key].better is False:
        return f"few {label}" if good else f"too many {label}"
    return label if good else f"below par on {label}"


def summary_line(players: Players, name: str, strengths: list, weaknesses: list,
                 catalogue: engine.Catalogue) -> str:  # fmt: skip
    """One line: role, best strength and main weakness."""
    profile = players.table.loc[name, "profile"].lower()
    text = f"{article(profile).capitalize()} {profile}"
    if strengths:
        text += f" who stands out for {trait(strengths[0], catalogue, good=True)}"
    if weaknesses:
        text += f"{';' if strengths else ':'} {trait(weaknesses[0], catalogue, good=False)}"
    return text + "."


def scout(players: Players, name: str) -> Scouting:
    """The full scouting read of one player."""
    family = players.table.loc[name, "family"]
    cat = catalogue(family)
    pool = engine.candidates(cat, players.pools[family], name)
    strengths = pick(pool, cat, STRENGTHS, good=True)
    weaknesses = pick(pool, cat, WEAKNESSES, good=False)
    return Scouting(
        player=name,
        headlines=engine.select(cat, pool),
        strengths=strengths,
        weaknesses=weaknesses,
        full_profile=engine.full_profile(cat, players.pools[family], name),
        role=role_sentence(players, name),
        summary=summary_line(players, name, strengths, weaknesses, cat),
    )


# --- the lists


def most_significant(players: Players, n: int = TOP) -> pd.DataFrame:
    """The top n ranked players of each family by overall score, family by family."""
    ranked = players.table[players.table["ranked"]]
    top = ranked.sort_values("overall", ascending=False).groupby("family", sort=False).head(n)
    order = {f: i for i, f in enumerate(positions.FAMILIES)}
    return top.sort_values(["family", "overall"], key=lambda c: c.map(order) if c.name ==
                           "family" else -c)  # fmt: skip


def semi_finalists() -> set[str]:
    """The four teams that reached the semi-finals."""
    matches = pd.read_parquet(data.MATCHES_FILE)
    semis = matches[matches["stage"] == "Semi-finals"]
    return set(pd.concat([semis["home_team_id"], semis["away_team_id"]]).map(data.teams()))


def overall_rank(table: pd.DataFrame) -> pd.Series:
    """Each player's overall score as a percentile of his family (1 = the best)."""
    return table.groupby("family")["overall"].rank(pct=True)


def ones_to_watch(players: Players) -> pd.DataFrame:
    """Ranked players in the top 10% of their family (among ranked players) whose team went
    out before the semi-finals: good players on teams that went home early."""
    ranked = players.table[players.table["ranked"]].copy()
    ranked["family_rank"] = overall_rank(ranked)
    outside = ~ranked["team"].isin(semi_finalists())
    watch = ranked[outside & (ranked["family_rank"] > 1 - WATCH_TOP)]
    return watch.sort_values("overall", ascending=False)


def breakouts(players: Players) -> pd.DataFrame:
    """Players with only 180-450 minutes in the top quarter of their whole family, and not
    already ones to watch: promising on a small sample."""
    table = players.table.copy()
    table["family_rank"] = overall_rank(table)
    low, high = BREAKOUT_MINUTES
    few = table["minutes"].between(low, high)
    new = ~table.index.isin(ones_to_watch(players).index)
    picked = table[few & new & (table["family_rank"] > 1 - BREAKOUT_TOP)]
    return picked.sort_values("overall", ascending=False)
