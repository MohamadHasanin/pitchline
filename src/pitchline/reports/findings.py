"""The findings engine: from a team's 53-measure profile, the 3-5 things that set it apart
from the other 23 teams, each as a sentence with its number and rank and a coaching
implication for the staff preparing to face it, plus "how to beat them".

Every measure gets a verdict for every team: high (top quarter of the teams), low (bottom
quarter) or around the median, each with a sentence and an implication: the full profile.
The headline findings are the measures that set the team apart most.

A measure is a headline finding only when the team is in the top or bottom quarter.
The most unusual come first (furthest from the median by rank, then by distance in spread),
at most two per phase of play, so one phase can't take every slot, and one per group of
measures that say the same thing (e.g. high turnovers and regain height).
"""

from dataclasses import dataclass

import pandas as pd

from pitchline.reports import profile, style

MOST, FEWEST = 5, 3
PER_PHASE = 2
QUARTER = 0.25  # a finding is in the top or bottom quarter of the teams
THIRD = 1 / 3  # the bar is lowered to a third when fewer than FEWEST pass it
HOW_TO_BEAT = 3
MEDIAN_ADVICE = "Nothing unusual: no specific plan needed."
# measures that tell the same story: only one of each group becomes a finding
RELATED = (
    {"ppda", "high_turnovers", "regain_height"},  # pressing high
    {"possession_share", "field_tilt"},  # control of the ball and the territory
    {"pass_completion", "losses_per_100"},  # ball security
    {"bypassed_per_pass", "line_breaking_share"},  # passing through the lines
    {"xg_per_shot", "box_shot_share", "clear_look_share"},  # quality of the shots
)
# where a coach looks first for a way to beat a team: how it defends, what it concedes,
# how it builds, then the rest
BEATING_ORDER = (profile.OUT_POSS, profile.CONCEDED, profile.IN_POSS, profile.CREATED,
                 profile.SET_PIECES, profile.STATE)  # fmt: skip

# key -> (high headline, its implication, low headline, its implication). {team}, {value}
# and {rank} (e.g. "the 2nd highest of 24") are filled in; implications speak to the staff
# preparing to face the team.
TEXTS = {
    "possession_share": (
        "{team} dominate the ball: {value} possession, {rank}.",
        "Expect long spells without the ball: stay compact, protect the centre, and break "
        "quickly when you win it.",
        "{team} are happy without the ball: {value} possession, {rank}.",
        "You will have the ball: plan how to break a set block, and guard against their "
        "counter-attacks when you lose it.",
    ),
    "pass_completion": (
        "{team} rarely give the ball away: {value} of passes completed, {rank}.",
        "Don't wait for mistakes: press on triggers (back passes, passes to the full-backs) "
        "rather than chasing the ball.",
        "{team} are loose in possession: {value} of passes completed, {rank}.",
        "Press them: errors will come, so set up to win the ball high and attack at once.",
    ),
    "long_ball_share": (
        "{team} go long often: {value} of open-play passes are long balls, {rank}.",
        "Win the first header and the second ball: a strong aerial defender on their target "
        "and bodies around the drop zone.",
        "{team} rarely go long: {value} of open-play passes are long balls, {rank}.",
        "They will try to play through you: press the short build-up and close the lanes "
        "into midfield.",
    ),
    "goal_kicks_short": (
        "{team} build from goal kicks: {value} played short, {rank}.",
        "Press their goal kicks man to man to force the keeper long or win the ball near "
        "their box.",
        "{team} kick long from the back: {value} of goal kicks played short, {rank}.",
        "Drop off and set up to win the long goal kick and the second ball, rather than "
        "pressing their keeper.",
    ),
    "progressive_passes_per_poss": (
        "{team} move the ball forward fast: {value} progressive passes per possession, {rank}.",
        "Block the forward passing lanes and press the passer early: don't let possession "
        "turn into territory.",
        "{team} struggle to pass the ball forward: {value} progressive passes per "
        "possession, {rank}.",
        "Hold a compact mid-block and be patient: they will circulate in front of you.",
    ),
    "progressive_carries_per_poss": (
        "{team} carry the ball forward: {value} progressive carries per possession, {rank}.",
        "Don't leave space for carriers to run into: step up early and double up on their "
        "dribblers.",
        "{team} seldom carry the ball forward: {value} progressive carries per possession, {rank}.",
        "Let the carrier come and mark the passing options instead.",
    ),
    "central_progression": (
        "{team} progress through the middle: {value} of progressive actions end centrally, {rank}.",
        "Narrow the pitch: screen the centre with your midfield and force them wide.",
        "{team} progress down the flanks: {value} of progressive actions end centrally, {rank}.",
        "Double up on the flanks and defend crosses: the middle is less of a threat.",
    ),
    "field_tilt": (
        "{team} pin opponents back: {value} field tilt, {rank}.",
        "Expect to defend deep for long spells: plan clearances to a target and quick outlets.",
        "{team} rarely play in the final third: {value} field tilt, {rank}.",
        "Push up: they struggle to reach your third, so a higher line costs little.",
    ),
    "xt_per_poss": (
        "{team} make possessions dangerous: {value} xT per possession, {rank}.",
        "Stop the ball at source: press their first pass and deny time to the deep playmakers.",
        "{team} create little threat on the ball: {value} xT per possession, {rank}.",
        "Let them have it in safe areas and save your energy for pressing in your half.",
    ),
    "bypassed_per_pass": (
        "{team}'s passes cut through: {value} opponents bypassed per pass, {rank} (360).",
        "Keep the distances between your lines short so their passes can't skip players.",
        "{team} pass in front of opponents: {value} bypassed per pass, {rank} (360).",
        "They rarely play through you: stay compact and let them recycle.",
    ),
    "bypassed_per_carry": (
        "{team} beat players by carrying: {value} opponents bypassed per carry, {rank} (360).",
        "Don't dive in on their carriers: delay, show them wide, and cover behind.",
        "{team}'s carries rarely beat anyone: {value} bypassed per carry, {rank} (360).",
        "Their carriers are not the danger: watch the passing lanes.",
    ),
    "line_breaking_share": (
        "{team} break lines with their passing: {value} of passes, {rank} (360).",
        "Close the gap between your midfield and defence, and press their line-breakers "
        "(progression page).",
        "{team} seldom break lines: {value} of passes, {rank} (360).",
        "A compact block in front of them should hold: make them go round, not through.",
    ),
    "between_lines_share": (
        "{team} find players between the lines: {value} of receptions, {rank} (360).",
        "Have a holding midfielder or a centre-back step out on receivers in the pocket "
        "and deny the turn.",
        "{team} rarely receive between the lines: {value} of receptions, {rank} (360).",
        "Squeeze up: they don't use the space between your lines, so you can defend higher.",
    ),
    "under_pressure_share": (
        "{team} often receive under pressure: {value} of receptions with an opponent "
        "within 3 m, {rank} (360).",
        "They are used to tight spaces: add a second presser to force the mistake.",
        "{team} usually receive in space: {value} of receptions under pressure, {rank} (360).",
        "Close receivers down faster: they are not used to pressure on the ball.",
    ),
    "back_pass_share": (
        "{team} recycle a lot: {value} of open-play passes go backwards, {rank}.",
        "Use their back passes as pressing triggers: step up as the ball goes back.",
        "{team} rarely play backwards: {value} of open-play passes, {rank}.",
        "They will force the ball forward: be ready to win it and counter.",
    ),
    "high_press_completion_gap": (
        "{team} keep their build-up under a high line: completion {value} against high "
        "lines, {rank}.",
        "Pressing high won't unsettle them: a mid-block may serve you better.",
        "{team}'s build-up suffers under a high line: completion {value} against high "
        "lines, {rank}.",
        "Press high: their passing from their own half drops when opponents push up.",
    ),
    "losses_own_third": (
        "{team} lose the ball deep: {value} of their losses come in their own third, {rank}.",
        "Press their build-up: turnovers near their goal are on offer.",
        "{team} rarely lose the ball deep: {value} of their losses in their own third, {rank}.",
        "Pressing their back line brings little: wait for losses higher up.",
    ),
    "losses_per_100": (
        "{team} give the ball away often: {value} losses per 100 actions, {rank}.",
        "Be patient and ready to counter: they will hand you possessions.",
        "{team} are secure on the ball: {value} losses per 100 actions, {rank}.",
        "Don't expect gifts: win the ball through organised pressure.",
    ),
    "box_entries": (
        "{team} get into the box often: {value} entries per match, {rank}.",
        "Defend your box in numbers and guard the edge for cut-backs.",
        "{team} rarely get into the box: {value} entries per match, {rank}.",
        "They will try from distance: block shots and crowd the edge of the box.",
    ),
    "crosses_per_entry": (
        "{team} cross a lot: {value} crosses per final-third entry, {rank}.",
        "Dominate your box in the air and close crossers down early.",
        "{team} rarely cross: {value} crosses per final-third entry, {rank}.",
        "Expect combinations through the middle: protect the edge of the box.",
    ),
    "take_ons": (
        "{team} take players on: {value} take-ons per match, {rank}.",
        "Don't leave your full-backs alone against their dribblers: double up.",
        "{team} seldom dribble: {value} take-ons per match, {rank}.",
        "They will pass rather than dribble: mark tight and read the pass.",
    ),
    "ppda": (
        "{team} sit off: {value} opponent passes per defensive action, {rank}.",
        "You will have time on the ball at the back: build patiently and draw them out.",
        "{team} press intensely: {value} opponent passes per defensive action, {rank}.",
        "Beat the first line quickly or go long: avoid slow build-up near your own goal.",
    ),
    "high_turnovers": (
        "{team} win the ball high up: {value} high turnovers per match, {rank}.",
        "Keep your build-up safe: no risky passes near your box, and an outlet ready.",
        "{team} rarely win the ball high up: {value} high turnovers per match, {rank}.",
        "Build from the back with confidence: their press seldom bites.",
    ),
    "counterpress_share": (
        "{team} counter-press: {value} of their pressures come straight after losing the "
        "ball, {rank}.",
        "When you win the ball, move it out of the area at once, ideally forward to a runner.",
        "{team} rarely counter-press: {value} of their pressures, {rank}.",
        "Win it and break: they drop rather than press, so transitions are open.",
    ),
    "defensive_line_height": (
        "{team} defend high: their back line averages {value} m from goal, {rank} (360).",
        "Attack the space behind: runs in behind and early balls over the top.",
        "{team} defend deep: their back line averages {value} m from goal, {rank} (360).",
        "Little space in behind: play into feet, overload wide, and shoot from the edge.",
    ),
    "defenders_near_ball": (
        "{team} swarm the ball: {value} defenders within 15 m of it, {rank} (360).",
        "Switch play quickly: the far side will be open.",
        "{team} leave space around the ball: {value} defenders within 15 m, {rank} (360).",
        "Combine quickly around the ball: one-twos and third-man runs will find space.",
    ),
    "team_length": (
        "{team} stretch without the ball: {value} m from back to front, {rank} (360).",
        "Use the gaps between their lines: receive between their midfield and defence.",
        "{team} stay compact without the ball: {value} m from back to front, {rank} (360).",
        "Little room between their lines: move them side to side and attack the flanks.",
    ),
    "pressing_distance": (
        "{team} press from a distance: {value} m from the carrier, {rank} (360).",
        "Their press gives you time: take a touch and pick the pass.",
        "{team} press tight: {value} m from the carrier, {rank} (360).",
        "Play one and two touch, and use bounce passes to beat the first presser.",
    ),
    "regain_height": (
        "{team} win the ball high: on average {value} m from their goal, {rank}.",
        "Expect pressure near your box: have a clear plan to play out or go long.",
        "{team} win the ball deep: on average {value} m from their goal, {rank}.",
        "They will sit: control midfield, but guard against counters when you lose it.",
    ),
    "aerial_win_rate": (
        "{team} win in the air: {value} of aerial duels, {rank}.",
        "Avoid long balls into their defenders: keep it on the ground.",
        "{team} lose in the air: {value} of aerial duels won, {rank}.",
        "Go direct: aim crosses and long balls at your strongest header.",
    ),
    "fouls_per_opp_poss": (
        "{team} foul often: {value} fouls per opponent possession, {rank}.",
        "Draw fouls in good areas: set pieces will come.",
        "{team} rarely foul: {value} fouls per opponent possession, {rank}.",
        "Few free kicks will come your way: don't count on set pieces.",
    ),
    "tackles_interceptions_padj": (
        "{team} are busy defenders: {value} tackles and interceptions per match "
        "(possession-adjusted), {rank}.",
        "Move the ball quickly: slow play into their pressure loses it.",
        "{team} make few tackles and interceptions: {value} per match "
        "(possession-adjusted), {rank}.",
        "Run at them: their players rarely engage.",
    ),
    "npxg": (
        "{team} create plenty: {value} non-penalty xG per match, {rank}.",
        "Defend in numbers and protect the box first.",
        "{team} create little: {value} non-penalty xG per match, {rank}.",
        "Keep a clean sheet first: one goal may be enough.",
    ),
    "xg_per_shot": (
        "{team} wait for good chances: {value} xG per shot, {rank}.",
        "Crowd the box: they don't shoot from range.",
        "{team} shoot from poor positions: {value} xG per shot, {rank}.",
        "Let them shoot from distance: block, and keep the box closed.",
    ),
    "box_shot_share": (
        "{team} shoot from inside the box: {value} of their shots, {rank}.",
        "Defend the box: shots from distance aren't their game.",
        "{team} shoot from range: {value} of their shots from inside the box, {rank}.",
        "Close shooters down at the edge of the box.",
    ),
    "clear_look_share": (
        "{team} get clear looks at goal: {value} of shots with at most one body in the "
        "way, {rank} (360).",
        "Get bodies between the ball and the goal: block the shooting lanes.",
        "{team} shoot into crowds: {value} of shots with a clear look, {rank} (360).",
        "Keep defenders in the shooting lanes: their shots will be blocked.",
    ),
    "finishing": (
        "{team} finish above expectation: {value} non-penalty goals over xG, {rank}.",
        "Even half-chances are dangerous against them: don't concede easy ones.",
        "{team} finish below expectation: {value} non-penalty goals against xG, {rank}.",
        "They waste chances: stay compact and patient.",
    ),
    "header_share": (
        "{team} threaten in the air: {value} of their shots are headers, {rank}.",
        "Defend crosses and set pieces with your best headers.",
        "{team} rarely head at goal: {value} of their shots, {rank}.",
        "The danger is cut-backs along the ground, not crosses.",
    ),
    "top_player_share": (
        "{team} lean on one player: {value} of xG + xA comes from their top player, {rank}.",
        "Shadow their key man (chances page): stop him and the threat drops.",
        "{team} spread the threat: their top player has {value} of xG + xA, {rank}.",
        "No single player to stop: defend zones, not a man.",
    ),
    "possessions_to_shot": (
        "{team} turn possession into shots: {value} of possessions end in one, {rank}.",
        "Stop their moves early: once they get going, they rarely fizzle out.",
        "{team} struggle to finish moves: {value} of possessions end in a shot, {rank}.",
        "Absorb pressure: their possessions rarely reach a shot.",
    ),
    "xg_against": (
        "{team} concede chances: {value} xG against per match, {rank}.",
        "Be ambitious: their defence lets opponents in.",
        "{team} concede little: {value} xG against per match, {rank}.",
        "Chances will be scarce: make set pieces and moments of quality count.",
    ),
    "central_box_conceded": (
        "{team} concede central chances: {value} of shots against come from the middle of "
        "the box, {rank}.",
        "Attack the centre of their box: cut-backs and runs between the centre-backs.",
        "{team} protect the central box: {value} of shots against come from it, {rank}.",
        "You will have to create from wide: far-post crosses and shots from the edge.",
    ),
    "conceded_after_regain": (
        "{team} are exposed in transition: {value} of shots against come within 15 s of "
        "losing the ball, {rank}.",
        "Counter-attack fast: win it and go.",
        "{team} are rarely caught in transition: {value} of shots against, {rank}.",
        "Counters won't come easily: build your attacks.",
    ),
    "bodies_in_cone_conceded": (
        "{team} put bodies in the way: {value} defenders between shooter and goal, {rank} (360).",
        "Shoot early, before they set, or move the ball to change the angle.",
        "{team} leave shooting lanes open: {value} bodies in the way, {rank} (360).",
        "Shoot: the lanes to their goal open up.",
    ),
    "goals_vs_xg_conceded": (
        "{team} have conceded more than expected: {value} goals over xG against, {rank}.",
        "Test their keeper: shots on target have gone in. (Small samples: variance.)",
        "{team} have conceded fewer than expected: {value} goals against xG, {rank}.",
        "Their keeper is in form: you will need clear chances. (Small samples: variance.)",
    ),
    "set_piece_xg_share": (
        "{team} lean on set pieces: {value} of their xG, {rank}.",
        "Avoid needless fouls and corners, and rehearse your set-piece defending.",
        "{team} rarely threaten from set pieces: {value} of their xG, {rank}.",
        "Their danger is open play: set pieces are a lesser worry.",
    ),
    "set_piece_xg_against": (
        "{team} are vulnerable at set pieces: {value} xG against per match, {rank}.",
        "Win corners and free kicks, and rehearse your best routines.",
        "{team} defend set pieces well: {value} xG against per match, {rank}.",
        "Don't rely on set pieces to score.",
    ),
    "short_corners": (
        "{team} play corners short: {value} of them, {rank}.",
        "Send a second player to the corner to stop the short routine.",
        "{team} cross almost every corner: {value} short, {rank}.",
        "Prepare for the cross: clear zonal and marking roles in the six-yard box.",
    ),
    "near_side_corners": (
        "{team} aim corners at the near side: {value} of crossed corners, {rank}.",
        "Guard the near post with a strong header.",
        "{team} rarely go to the near side: {value} of crossed corners, {rank}.",
        "Expect deliveries to the centre and the far post.",
    ),
    "shots_per_corner": (
        "{team} create from corners: {value} shots per corner, {rank}.",
        "Defend corners with your strongest set-up (routines on the set-piece page).",
        "{team} create little from corners: {value} shots per corner, {rank}.",
        "Corners aren't their weapon: don't overcommit to defending them.",
    ),
    "penalties_won": (
        "{team} win penalties: {value} per match, {rank}.",
        "Stay on your feet in the box: they draw contact.",
        "{team} rarely win penalties: {value} per match, {rank}.",
        "They seldom draw fouls in the box.",
    ),
    "late_xg_share": (
        "{team} finish strongly: {value} of their npxG comes after minute 75, {rank}.",
        "Manage the last 15 minutes: fresh legs and concentration.",
        "{team} fade late: {value} of their npxG comes after minute 75, {rank}.",
        "Push in the last quarter of the match: their threat drops.",
    ),
    "chasing_npxg_gain": (
        "{team} respond when behind: {value} npxG per 90 trailing versus level, {rank}.",
        "Score first, but don't sit back: they raise their game.",
        "{team} struggle when behind: {value} npxG per 90 trailing versus level, {rank}.",
        "Score first: they don't respond well to going behind.",
    ),
}


# the report page whose charts back up each phase's findings (titles as on the pages)
PAGES = {
    profile.OUT_POSS: "Out of possession",
    profile.CREATED: "Chances",
    profile.CONCEDED: "Chances",
    profile.SET_PIECES: "Set pieces and game state",
    profile.STATE: "Set pieces and game state",
}
BUILD_UP = {"possession_share", "pass_completion", "long_ball_share", "goal_kicks_short",
            "back_pass_share", "high_press_completion_gap"}  # fmt: skip


def page_of(key: str) -> str:
    """The title of the page with the charts behind a measure."""
    phase = profile.BY_KEY[key].phase
    if phase == profile.IN_POSS:
        if key in BUILD_UP:
            return "In possession: build-up"
        return "In possession: progression and losses"
    return PAGES[phase]


@dataclass(frozen=True)
class Finding:
    team: str
    key: str
    phase: str
    value: float
    percentile: float  # 0 lowest .. 1 highest among the teams with a value
    side: str  # "high" or "low"
    rank: str  # e.g. "the 2nd highest of 24"
    headline: str
    implication: str
    weakness: bool  # the team is on the bad side of a quality measure
    verdict: str  # "high" or "low" (top or bottom quarter), or "median" in between
    label: str  # the measure, e.g. "Pressing distance to the carrier, m"
    shown: str  # the value as displayed, e.g. "2.62"

    @property
    def extremeness(self) -> float:
        return abs(self.percentile - 0.5)

    @property
    def text(self) -> str:
        """The sentence for the full profile: the headline, or a plain one near the median."""
        if self.verdict != "median":
            return self.headline
        label = lower(self.label)
        return f"{self.team} are close to the median on {label}: {self.shown}, {self.rank}."

    @property
    def advice(self) -> str:
        """The implication for the full profile; none near the median."""
        return self.implication if self.verdict != "median" else MEDIAN_ADVICE


def lower(label: str) -> str:
    """A label inside a sentence: lower-case first letter, unless it starts an acronym
    (PPDA, xG stays as is)."""
    return label if label[:2].isupper() or label[0].islower() else label[0].lower() + label[1:]


def verdict(percentile: float) -> str:
    """high or low in the top or bottom quarter of the teams, else median."""
    if percentile >= 1 - QUARTER:
        return "high"
    return "low" if percentile <= QUARTER else "median"


def rank_text(values: pd.Series, team: str, side: str) -> str:
    """'the highest of 24', '3rd lowest of 21', among the teams with a value."""
    values = values.dropna()
    place = int(values.rank(ascending=side == "low", method="min")[team])
    word = "highest" if side == "high" else "lowest"
    nth = "the" if place == 1 else style.ordinal(place)
    return f"{nth} {word} of {len(values)}"


def candidates(table: pd.DataFrame, team: str) -> list[Finding]:
    """Every measure the team has a value for, as a finding on its side of the median, most
    unusual first: by rank, then by how far it is from the median in units of spread."""
    pct = profile.percentiles(table)
    spread = (table - table.median()).abs() / table.std().replace(0, 1)
    out = []
    for m in profile.MEASURES:
        value = table.loc[team, m.key]
        if pd.isna(value):
            continue
        p = float(pct.loc[team, m.key])
        side = "high" if p >= 0.5 else "low"
        high, high_do, low, low_do = TEXTS[m.key]
        fill = {"team": team, "value": m.fmt.format(value),
                "rank": rank_text(table[m.key], team, side)}  # fmt: skip
        weakness = m.better is not None and (side == "high") != m.better
        out.append(
            Finding(
                team=team,
                key=m.key,
                phase=m.phase,
                value=float(value),
                percentile=p,
                side=side,
                rank=fill["rank"],
                headline=(high if side == "high" else low).format(**fill),
                implication=high_do if side == "high" else low_do,
                weakness=weakness,
                verdict=verdict(p),
                label=m.label,
                shown=fill["value"],
            )
        )
    order = {f.key: (-f.extremeness, -spread.loc[team, f.key]) for f in out}
    return sorted(out, key=lambda f: order[f.key])


def related(a: Finding, b: Finding) -> bool:
    """Whether two findings tell the same story."""
    return any({a.key, b.key} <= group for group in RELATED)


def select(pool: list[Finding], bar: float = QUARTER) -> list[Finding]:
    """Up to MOST findings from the pool (most unusual first) in the top or bottom `bar` of
    the teams, at most PER_PHASE per phase; the bar drops to a third if fewer than FEWEST
    pass it."""
    chosen: list[Finding] = []
    per_phase: dict[str, int] = {}
    for f in pool:
        if f.extremeness < 0.5 - bar or len(chosen) == MOST:
            continue
        if per_phase.get(f.phase, 0) == PER_PHASE or any(related(f, c) for c in chosen):
            continue
        chosen.append(f)
        per_phase[f.phase] = per_phase.get(f.phase, 0) + 1
    if len(chosen) < FEWEST and bar < THIRD:
        return select(pool, THIRD)
    return chosen


def how_to_beat(pool: list[Finding]) -> list[str]:
    """Three ways to beat the team: the implications of its most marked weaknesses (the bad
    side of a quality measure, in the top or bottom third), taken in BEATING_ORDER and one
    per phase first, then any other weakness, then its most unusual measures of style."""
    marked = [f for f in pool if f.extremeness >= 0.5 - THIRD]  # pool: most unusual first
    weak = sorted((f for f in marked if f.weakness), key=lambda f: BEATING_ORDER.index(f.phase))
    first_per_phase = [f for i, f in enumerate(weak) if f.phase not in {w.phase for w in weak[:i]}]
    of_style = [f for f in marked if profile.BY_KEY[f.key].better is None]
    picked: list[Finding] = []
    for f in first_per_phase + weak + of_style:
        if f not in picked:
            picked.append(f)
    return [f.implication for f in picked[:HOW_TO_BEAT]]


def full_profile(table: pd.DataFrame, team: str) -> list[Finding]:
    """Every measure the team has a value for, in catalogue order (phase by phase), each with
    its verdict, sentence and implication."""
    by_key = {f.key: f for f in candidates(table, team)}
    return [by_key[m.key] for m in profile.MEASURES if m.key in by_key]


def findings(table: pd.DataFrame, team: str) -> tuple[list[Finding], list[str]]:
    """The team's findings and its 'how to beat them'."""
    pool = candidates(table, team)
    return select(pool), how_to_beat(pool)
