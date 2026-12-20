"""What a player is judged on: each position family's template (the metrics, grouped by
skill) and its playing roles, the "profiles" of the scouting reports.

Metrics are per 90 minutes and possession-adjusted where player_totals has it (_padj_p90:
counts scaled as if each match had been 50/50), rates over the tournament otherwise; "360"
marks those from freeze frames. A few are derived from player_totals columns (DERIVED).

A role is a weighted set of its family's metrics; a player's fit for it is the weighted
average of his percentiles within the family, turned so more is better (fewer ball losses
score high). His profile is the role he fits best. Roles are rules, not clusters: with
19-58 players per family, clusters are unstable and their labels arbitrary, while a rule
has a name a coach knows and weights anyone can read.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pitchline.reports.engine import Measure
from pitchline.reports.positions import AM, CB, CM, FB, GK, ST, WG

SKILLS = ("goalkeeping", "passing", "carrying", "receiving", "creating", "shooting",
          "defending", "pressing", "aerial")  # fmt: skip
KEEP, PASS, CARRY, RECEIVE, CREATE, SHOOT, DEFEND, PRESS, AIR = SKILLS


def per_shot(t: pd.DataFrame) -> pd.Series:
    return t["npxg"] / t["shots"].replace(0, np.nan)


# metrics not in player_totals, from its columns
DERIVED = {
    "npxg_per_shot": per_shot,
    "np_goals_minus_xg": lambda t: t["npg"] - t["npxg"],
    "ball_losses_p90": lambda t: t["dispossessed_p90"] + t["bad_touches_p90"],
    "claims_punches_p90": lambda t: t["claims_p90"] + t["punches_p90"],
}

# every metric any template uses: key -> (label, skill, format, more is better?)
METRICS = {
    # goalkeeping
    "save_pct": ("Save %", KEEP, "{:.0%}", True),
    "saves_p90": ("Saves", KEEP, "{:.2f}", True),
    "goals_conceded_p90": ("Goals conceded", KEEP, "{:.2f}", False),
    "claims_punches_p90": ("Claims and punches", KEEP, "{:.2f}", True),
    "pick_ups_p90": ("Pick-ups", KEEP, "{:.2f}", None),
    # passing
    "passes_completed_padj_p90": ("Passes completed", PASS, "{:.1f}", True),
    "pass_completion": ("Pass completion", PASS, "{:.0%}", True),
    "progressive_passes_padj_p90": ("Progressive passes", PASS, "{:.2f}", True),
    "passes_into_final_third_padj_p90": ("Passes into the final third", PASS, "{:.2f}", True),
    "long_balls_p90": ("Long balls", PASS, "{:.2f}", None),
    "long_balls_completed_p90": ("Long balls completed", PASS, "{:.2f}", True),
    "long_ball_completion": ("Long-ball completion", PASS, "{:.0%}", True),
    "line_breaking_share": ("Line-breaking passes (360)", PASS, "{:.1%}", True),
    "opponents_bypassed_per_pass": ("Opponents bypassed per pass (360)", PASS, "{:.2f}", True),
    "xg_buildup_p90": ("xG buildup", PASS, "{:.2f}", True),
    "ball_losses_p90": ("Ball losses", PASS, "{:.2f}", False),
    # carrying
    "progressive_carries_padj_p90": ("Progressive carries", CARRY, "{:.2f}", True),
    "opponents_bypassed_per_carry": (
        "Opponents bypassed per carry (360)",
        CARRY,
        "{:.2f}",
        True,
    ),  # fmt: skip
    "take_ons_completed_padj_p90": ("Take-ons completed", CARRY, "{:.2f}", True),
    "take_on_success": ("Take-on success", CARRY, "{:.0%}", True),
    "carry_distance_p90": ("Carry distance, m", CARRY, "{:.0f}", None),
    # receiving
    "between_lines_share": ("Receptions between the lines (360)", RECEIVE, "{:.0%}", True),
    "under_pressure_share": ("Receptions under pressure (360)", RECEIVE, "{:.0%}", None),
    "fouls_won_p90": ("Fouls won", RECEIVE, "{:.2f}", True),
    # creating
    "key_passes_p90": ("Key passes", CREATE, "{:.2f}", True),
    "xa_p90": ("Expected assists (xA)", CREATE, "{:.2f}", True),
    "passes_into_box_padj_p90": ("Passes into the box", CREATE, "{:.2f}", True),
    "crosses_completed_p90": ("Crosses completed", CREATE, "{:.2f}", True),
    "xt_padj_p90": ("Threat added (xT)", CREATE, "{:.3f}", True),
    "xg_chain_p90": ("xG chain", CREATE, "{:.2f}", True),
    # shooting
    "npxg_padj_p90": ("Non-penalty xG", SHOOT, "{:.2f}", True),
    "shots_padj_p90": ("Shots", SHOOT, "{:.2f}", True),
    "npxg_per_shot": ("npxG per shot", SHOOT, "{:.3f}", True),
    "np_goals_minus_xg": ("Non-penalty goals minus xG", SHOOT, "{:+.1f}", True),
    "touches_in_box_padj_p90": ("Touches in the box", SHOOT, "{:.2f}", True),
    # defending
    "tackles_padj_p90": ("Tackles", DEFEND, "{:.2f}", True),
    "interceptions_padj_p90": ("Interceptions", DEFEND, "{:.2f}", True),
    "clearances_padj_p90": ("Clearances", DEFEND, "{:.2f}", True),
    "recoveries_padj_p90": ("Ball recoveries", DEFEND, "{:.2f}", True),
    "defensive_vaep_p90": ("Defensive value (VAEP)", DEFEND, "{:.3f}", True),
    # pressing
    "pressures_padj_p90": ("Pressures", PRESS, "{:.1f}", True),
    "counterpressures_p90": ("Counter-pressures", PRESS, "{:.2f}", True),
    # aerial
    "aerials_won_padj_p90": ("Aerial duels won", AIR, "{:.2f}", True),
    "aerial_win_rate": ("Aerial win rate", AIR, "{:.0%}", True),
}

# each family's template, in reading order; values are per 90 unless the label says
TEMPLATES = {
    GK: ["save_pct", "saves_p90", "goals_conceded_p90", "claims_punches_p90", "pick_ups_p90",
         "passes_completed_padj_p90", "pass_completion", "progressive_passes_padj_p90",
         "long_balls_p90", "long_ball_completion", "defensive_vaep_p90"],
    CB: ["passes_completed_padj_p90", "pass_completion", "progressive_passes_padj_p90",
         "passes_into_final_third_padj_p90", "long_ball_completion", "line_breaking_share",
         "opponents_bypassed_per_pass", "ball_losses_p90", "progressive_carries_padj_p90",
         "opponents_bypassed_per_carry", "tackles_padj_p90", "interceptions_padj_p90",
         "clearances_padj_p90", "recoveries_padj_p90", "defensive_vaep_p90",
         "aerials_won_padj_p90", "aerial_win_rate"],
    FB: ["passes_completed_padj_p90", "progressive_passes_padj_p90", "line_breaking_share",
         "ball_losses_p90", "progressive_carries_padj_p90", "take_ons_completed_padj_p90",
         "opponents_bypassed_per_carry", "crosses_completed_p90", "passes_into_box_padj_p90",
         "key_passes_p90", "xa_p90", "tackles_padj_p90", "interceptions_padj_p90",
         "recoveries_padj_p90", "defensive_vaep_p90", "pressures_padj_p90",
         "counterpressures_p90", "aerial_win_rate"],
    CM: ["passes_completed_padj_p90", "pass_completion", "progressive_passes_padj_p90",
         "passes_into_final_third_padj_p90", "long_balls_completed_p90", "line_breaking_share",
         "xg_buildup_p90", "ball_losses_p90", "progressive_carries_padj_p90",
         "opponents_bypassed_per_carry", "under_pressure_share", "key_passes_p90",
         "xg_chain_p90", "npxg_padj_p90", "touches_in_box_padj_p90", "tackles_padj_p90",
         "interceptions_padj_p90", "recoveries_padj_p90", "pressures_padj_p90",
         "counterpressures_p90", "aerial_win_rate"],
    AM: ["passes_completed_padj_p90", "line_breaking_share", "ball_losses_p90",
         "progressive_carries_padj_p90", "take_ons_completed_padj_p90",
         "opponents_bypassed_per_carry", "between_lines_share", "key_passes_p90", "xa_p90",
         "passes_into_box_padj_p90", "xt_padj_p90", "npxg_padj_p90", "shots_padj_p90",
         "touches_in_box_padj_p90", "pressures_padj_p90", "counterpressures_p90",
         "recoveries_padj_p90"],
    WG: ["ball_losses_p90", "progressive_carries_padj_p90", "take_ons_completed_padj_p90",
         "take_on_success", "opponents_bypassed_per_carry", "carry_distance_p90",
         "between_lines_share", "crosses_completed_p90", "key_passes_p90", "xa_p90",
         "passes_into_box_padj_p90", "xt_padj_p90", "npxg_padj_p90", "shots_padj_p90",
         "npxg_per_shot", "touches_in_box_padj_p90", "pressures_padj_p90",
         "counterpressures_p90"],
    ST: ["passes_completed_padj_p90", "ball_losses_p90", "between_lines_share",
         "under_pressure_share", "fouls_won_p90", "key_passes_p90", "xa_p90", "xg_chain_p90",
         "npxg_padj_p90", "shots_padj_p90", "npxg_per_shot", "np_goals_minus_xg",
         "touches_in_box_padj_p90", "pressures_padj_p90", "counterpressures_p90",
         "recoveries_padj_p90", "aerials_won_padj_p90", "aerial_win_rate"],
}  # fmt: skip


@dataclass(frozen=True)
class Role:
    name: str
    family: str
    summary: str  # what the role does, for the reports
    weights: dict[str, int]  # template metric -> importance, 1 (supporting) to 3 (defining)


ROLES = [
    Role("Shot-stopper", GK, "keeps shots out", {
        "save_pct": 3, "saves_p90": 2, "goals_conceded_p90": 2, "claims_punches_p90": 1}),
    Role("Ball-playing keeper", GK, "starts attacks and sweeps behind the line", {
        "pass_completion": 2, "long_ball_completion": 2, "progressive_passes_padj_p90": 2,
        "passes_completed_padj_p90": 1, "pick_ups_p90": 1, "defensive_vaep_p90": 1}),
    Role("Ball-playing centre-back", CB, "breaks lines with his passing", {
        "progressive_passes_padj_p90": 3, "line_breaking_share": 3,
        "opponents_bypassed_per_pass": 2, "passes_into_final_third_padj_p90": 2,
        "long_ball_completion": 1, "pass_completion": 1}),
    Role("Carrying centre-back", CB, "steps out and carries the ball forward", {
        "progressive_carries_padj_p90": 3, "opponents_bypassed_per_carry": 3,
        "passes_into_final_third_padj_p90": 1}),
    Role("Stopper", CB, "wins the ball and the air", {
        "tackles_padj_p90": 2, "interceptions_padj_p90": 2, "clearances_padj_p90": 2,
        "aerials_won_padj_p90": 2, "aerial_win_rate": 2, "defensive_vaep_p90": 1}),
    Role("Attacking wing-back", FB, "gets forward to cross and create", {
        "crosses_completed_p90": 3, "passes_into_box_padj_p90": 2, "xa_p90": 2,
        "progressive_carries_padj_p90": 2, "take_ons_completed_padj_p90": 1,
        "key_passes_p90": 1}),
    Role("Inverted full-back", FB, "joins the build-up and passes through the lines", {
        "passes_completed_padj_p90": 3, "progressive_passes_padj_p90": 2,
        "line_breaking_share": 2, "ball_losses_p90": 1}),
    Role("Defensive full-back", FB, "defends his flank first", {
        "tackles_padj_p90": 3, "interceptions_padj_p90": 2, "recoveries_padj_p90": 2,
        "defensive_vaep_p90": 2, "aerial_win_rate": 1}),
    Role("Deep-lying playmaker", CM, "dictates from deep and breaks lines", {
        "progressive_passes_padj_p90": 3, "line_breaking_share": 3,
        "passes_completed_padj_p90": 2, "long_balls_completed_p90": 2, "xg_buildup_p90": 2,
        "pass_completion": 1, "under_pressure_share": 1}),
    Role("Ball-winner", CM, "wins the ball back and presses", {
        "tackles_padj_p90": 3, "interceptions_padj_p90": 3, "recoveries_padj_p90": 2,
        "pressures_padj_p90": 2, "counterpressures_p90": 1, "aerial_win_rate": 1}),
    Role("Box-to-box midfielder", CM, "covers ground and arrives in the box", {
        "progressive_carries_padj_p90": 2, "npxg_padj_p90": 2, "touches_in_box_padj_p90": 2,
        "xg_chain_p90": 2, "recoveries_padj_p90": 1, "pressures_padj_p90": 1,
        "opponents_bypassed_per_carry": 1}),
    Role("Creator", AM, "the No. 10: finds the final pass between the lines", {
        "key_passes_p90": 3, "xa_p90": 3, "passes_into_box_padj_p90": 2,
        "between_lines_share": 2, "xt_padj_p90": 2}),
    Role("Shadow striker", AM, "arrives in the box to shoot", {
        "npxg_padj_p90": 3, "touches_in_box_padj_p90": 3, "shots_padj_p90": 2}),
    Role("Pressing 10", AM, "leads the press from midfield", {
        "pressures_padj_p90": 3, "counterpressures_p90": 2, "recoveries_padj_p90": 2}),
    Role("Inside forward", WG, "cuts inside to shoot", {
        "npxg_padj_p90": 3, "shots_padj_p90": 2, "touches_in_box_padj_p90": 2,
        "npxg_per_shot": 1}),
    Role("Wide creator", WG, "creates from wide with crosses and passes", {
        "crosses_completed_p90": 3, "xa_p90": 2, "key_passes_p90": 2,
        "passes_into_box_padj_p90": 2, "xt_padj_p90": 1}),
    Role("1v1 dribbler", WG, "beats his man and carries the ball", {
        "take_ons_completed_padj_p90": 3, "take_on_success": 2,
        "progressive_carries_padj_p90": 2, "opponents_bypassed_per_carry": 2}),
    Role("Poacher", ST, "lives in the box and gets on the end of chances", {
        "npxg_padj_p90": 3, "npxg_per_shot": 2, "touches_in_box_padj_p90": 2,
        "np_goals_minus_xg": 1, "shots_padj_p90": 1}),
    Role("Target forward", ST, "wins the ball in the air and holds it up", {
        "aerials_won_padj_p90": 3, "aerial_win_rate": 2, "fouls_won_p90": 2,
        "passes_completed_padj_p90": 1}),
    Role("Pressing forward", ST, "presses from the front and wins the ball back", {
        "pressures_padj_p90": 3, "counterpressures_p90": 2, "recoveries_padj_p90": 2}),
    Role("Link-up forward", ST, "drops between the lines to connect play", {
        "key_passes_p90": 2, "xa_p90": 2, "passes_completed_padj_p90": 2,
        "between_lines_share": 2, "xg_chain_p90": 1}),
]  # fmt: skip


def measures(family: str) -> list[Measure]:
    """The family's template as catalogue entries for the shared engine."""
    out = []
    for key in TEMPLATES[family]:
        label, skill, fmt, better = METRICS[key]
        out.append(Measure(key, label, skill, fmt, better))
    return out


def roles(family: str) -> list[Role]:
    return [r for r in ROLES if r.family == family]
