"""The findings engine shared by the team and player reports: rank a subject (a team, a
player) among its pool on each measure of a catalogue, give every measure a verdict (high,
low or around the median) with a sentence and an implication, and pick the few that set
the subject apart most.

A catalogue holds what is specific to one kind of report: its measures, the four texts of
each (high and low, each with its implication), the groups of measures that tell the same
story, and the caps. Texts are filled with the subject's name (under the catalogue's
`name_field`, e.g. {team}), {value} and {rank} (e.g. "the 2nd highest of 24").
"""

from dataclasses import dataclass, field

import pandas as pd

from pitchline.reports import style

QUARTER = 0.25  # high or low: the top or bottom quarter of the pool
THIRD = 1 / 3  # the bar is lowered to a third when too few pass a quarter


@dataclass(frozen=True)
class Measure:
    """One catalogue entry: what it is, how to show it, and whether more is better (None for
    a measure of style, which is ranked from the highest)."""

    key: str
    label: str
    group: str  # e.g. a phase of play for a team, a skill (passing, defending) for a player
    fmt: str
    better: bool | None


@dataclass(frozen=True)
class Catalogue:
    measures: list[Measure]
    texts: dict[str, tuple[str, str, str, str]]  # high, its implication, low, its implication
    name_field: str  # the subject's placeholder in the texts, e.g. "team"
    median_text: str  # near the median, e.g. "{team} are close to the median on {label}: ..."
    median_advice: str
    related: tuple[set[str], ...] = ()  # measures that tell the same story: one becomes a finding
    per_group: int = 2  # headline findings per group at most
    most: int = 5
    fewest: int = 3
    fill: dict[str, str] = field(default_factory=dict)  # more placeholders, e.g. the pool
    by_key: dict[str, Measure] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "by_key", {m.key: m for m in self.measures})

    def tell_same_story(self, a: "Finding", b: "Finding") -> bool:
        return any({a.key, b.key} <= group for group in self.related)


@dataclass(frozen=True)
class Finding:
    subject: str
    key: str
    group: str
    value: float
    percentile: float  # 0 lowest .. 1 highest among the pool members with a value
    side: str  # "high" or "low"
    rank: str  # e.g. "the 2nd highest of 24"
    headline: str
    implication: str
    weakness: bool  # the subject is on the bad side of a quality measure
    verdict: str  # "high" or "low" (top or bottom quarter), or "median" in between
    label: str  # the measure, e.g. "Pressing distance to the carrier, m"
    shown: str  # the value as displayed, e.g. "2.62"
    text: str  # for the full profile: the headline, or a plain sentence near the median
    advice: str  # for the full profile: the implication, or none near the median

    @property
    def extremeness(self) -> float:
        return abs(self.percentile - 0.5)


def percentiles(table: pd.DataFrame) -> pd.DataFrame:
    """Where each value sits among the pool members with one, from 0 (lowest) to 1 (highest),
    whatever the direction: how unusual it is, which is what findings are picked by."""
    return (table.rank(method="average") - 0.5) / table.notna().sum()


def places(table: pd.DataFrame, measures: list[Measure]) -> pd.DataFrame:
    """Each member's place on each measure among those with a value: 1 is the best, or the
    highest for a measure of style."""
    return pd.DataFrame(
        {m.key: table[m.key].rank(ascending=m.better is False, method="min") for m in measures}
    )


def oriented(table: pd.DataFrame, measures: list[Measure]) -> pd.DataFrame:
    """Every member's percentiles (0 to 1) on the measures, turned so more is better for
    quality measures (a low PPDA scores high) and plain for measures of style."""
    pct = percentiles(table[[m.key for m in measures]])
    flip = [m.key for m in measures if m.better is False]
    pct[flip] = 1 - pct[flip]
    return pct


def oriented_percentiles(table: pd.DataFrame, name: str, measures: list[Measure]) -> pd.Series:
    """One member's oriented percentiles, 0-100: for pizzas."""
    return (oriented(table, measures).loc[name] * 100).round().astype(int)


def lower(label: str) -> str:
    """A label inside a sentence: lower-case first letter, unless it starts an acronym
    (PPDA, xG stays as is)."""
    return label if label[:2].isupper() or label[0].islower() else label[0].lower() + label[1:]


def verdict(percentile: float) -> str:
    """high or low in the top or bottom quarter of the pool, else median."""
    if percentile >= 1 - QUARTER:
        return "high"
    return "low" if percentile <= QUARTER else "median"


def rank_text(values: pd.Series, name: str, side: str) -> str:
    """'the highest of 24', '3rd lowest of 21', among the pool members with a value."""
    values = values.dropna()
    place = int(values.rank(ascending=side == "low", method="min")[name])
    word = "highest" if side == "high" else "lowest"
    nth = "the" if place == 1 else style.ordinal(place)
    return f"{nth} {word} of {len(values)}"


def candidates(catalogue: Catalogue, table: pd.DataFrame, name: str) -> list[Finding]:
    """Every measure the subject has a value for, as a finding on its side of the median,
    most unusual first: by rank, then by how far it is from the median in units of spread."""
    pct = percentiles(table)
    spread = (table - table.median()).abs() / table.std().replace(0, 1)
    out = []
    for m in catalogue.measures:
        value = table.loc[name, m.key]
        if pd.isna(value):
            continue
        p = float(pct.loc[name, m.key])
        side = "high" if p >= 0.5 else "low"
        high, high_do, low, low_do = catalogue.texts[m.key]
        fill = {catalogue.name_field: name, "value": m.fmt.format(value),
                "rank": rank_text(table[m.key], name, side), **catalogue.fill}  # fmt: skip
        headline = (high if side == "high" else low).format(**fill)
        implication = high_do if side == "high" else low_do
        judged = verdict(p)
        out.append(
            Finding(
                subject=name,
                key=m.key,
                group=m.group,
                value=float(value),
                percentile=p,
                side=side,
                rank=fill["rank"],
                headline=headline,
                implication=implication,
                weakness=m.better is not None and (side == "high") != m.better,
                verdict=judged,
                label=m.label,
                shown=fill["value"],
                text=headline if judged != "median"
                else catalogue.median_text.format(**fill, label=lower(m.label)),
                advice=implication if judged != "median" else catalogue.median_advice,
            )
        )  # fmt: skip
    order = {f.key: (-f.extremeness, -spread.loc[name, f.key]) for f in out}
    return sorted(out, key=lambda f: order[f.key])


def select(catalogue: Catalogue, pool: list[Finding], bar: float = QUARTER) -> list[Finding]:
    """Up to `most` findings from the pool (most unusual first) in the top or bottom `bar`
    of the subjects, at most `per_group` per group and one per story; the bar drops to a
    third if fewer than `fewest` pass it."""
    chosen: list[Finding] = []
    per_group: dict[str, int] = {}
    for f in pool:
        if f.extremeness < 0.5 - bar or len(chosen) == catalogue.most:
            continue
        if per_group.get(f.group, 0) == catalogue.per_group or any(
            catalogue.tell_same_story(f, c) for c in chosen
        ):
            continue
        chosen.append(f)
        per_group[f.group] = per_group.get(f.group, 0) + 1
    if len(chosen) < catalogue.fewest and bar < THIRD:
        return select(catalogue, pool, THIRD)
    return chosen


def full_profile(catalogue: Catalogue, table: pd.DataFrame, name: str) -> list[Finding]:
    """Every measure the subject has a value for, in catalogue order (group by group), each
    with its verdict, sentence and implication."""
    by_key = {f.key: f for f in candidates(catalogue, table, name)}
    return [by_key[m.key] for m in catalogue.measures if m.key in by_key]
