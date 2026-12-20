# pitchline
Football analytics pipeline: raw event data → canonical schema → match and scouting reports. First use case: Euro 2024 (StatsBomb open data).

## Data sources and credits
- **Event data:** [StatsBomb open data](https://github.com/statsbomb/open-data), Euro 2024. Every chart and report credits StatsBomb as the data source, as their user agreement requires.
- **xT grid:** Karun Singh, ["Introducing Expected Threat (xT)"](https://karun.in/blog/expected-threat.html). The published 12 × 8 grid, fitted on the 2017/18 Premier League season, is stored unchanged in `src/pitchline/metrics/xt_grid.json`.
- **SPADL vocabulary:** action types, results and body parts follow [socceraction](https://github.com/ML-KULeuven/socceraction) (MIT licence), from Decroos et al., "Actions Speak Louder than Goals: Valuing Player Actions in Soccer" (KDD 2019).
- **Charts:** pitches and the profile pizza are drawn with [mplsoccer](https://github.com/andrewRowlinson/mplsoccer) (MIT licence) on matplotlib.
- **Font:** [Inter](https://github.com/rsms/inter) by Rasmus Andersson, under the SIL Open Font License 1.1. Its Regular, SemiBold and Bold files are bundled in `src/pitchline/reports/assets/fonts/` with the licence (`OFL.txt`).

## Reports
Two PDFs per team, for any of the 24, in `reports/`:

```bash
make pipeline && make reports                        # England and Spain, and the scouting report
make reports TEAMS="Croatia Czech_Republic"          # any teams; underscores for spaces
```

| Team analysis (`<team>_analysis.pdf`, 6 pages) | Opposition report (`<team>_opposition.pdf`, 9 pages) |
|---|---|
| ![Spain: team analysis](reports/thumbnails/spain_analysis.png) | ![Spain: opposition report](reports/thumbnails/spain_opposition.png) |
| Cover (record, matches and formations, profile against the 24 teams), then in possession (build-up; progression and losses), out of possession, chances, and set pieces and game state. Description only, no conclusions. | Summary (the 5 headline findings, each with its 24-team strip, and how to beat them), the full profile (a verdict on all 53 measures), then the same pages as the team analysis, as evidence. |

Every number is read or aggregated from the gold tables over all of a team's matches, the penalty shoot-out left out. 360 measures (marked "360") count only the players StatsBomb's camera saw.

**How the findings are made.** Each team is placed among the 24 on 53 measures (`src/pitchline/reports/profile.py`). A measure is *high* or *low* when the team is in the top or bottom quarter of the teams, else *around the median*, and each verdict has a sentence and a coaching implication for the staff preparing to face the team (`findings.py`). The headline findings are the most unusual measures, at most two per phase of play and one per group of measures that tell the same story. *How to beat them* takes the team's clearest weaknesses, starting with how it defends. The text is written by rules, not by hand, so it can miss context a human analyst would add, such as a team defending a lead.

**The finalists**, from their reports:

- **Spain** win the ball high up (5.1 high turnovers per match, the highest of 24) and turn possession into shots (21.2% of possessions, the highest), finish above expectation (+3.4 non-penalty goals over xG, the highest), defend high (back line 44 m from goal, 2nd highest) and rarely give the ball away (88% pass completion, 2nd highest). *To beat them:* use the time their press gives you, press high (their own-half completion drops 5.9 points against high lines), and close shooters down at the edge of the box.
- **England** rarely receive between the lines (10.4% of receptions, 2nd lowest), are secure on the ball (8.0 losses per 100 actions, 2nd lowest), shoot into crowds (48% of shots with a clear look, 4th lowest), counter-press (21% of pressures, 4th highest) and win the ball high (50 m from their goal, 4th highest). *To beat them:* combine quickly around the ball, shoot (the lanes to their goal open up), and squeeze up, since they don't use the space between your lines.

## Scouting
Every player with 180+ minutes (265 of them) gets a scouting profile against the players of his position; 191 with 270+ minutes are ranked. `make reports` also writes the tournament scouting report, and any player's profile is one command away:

```bash
make player PLAYER="Lamine Yamal"                    # any case, accents optional: "yamal", "simon"
```

| Tournament report (`euro2024_scouting.pdf`, 59 pages) | A player's profile (`players/<name>.pdf`, 4 pages, not kept in git) |
|---|---|
| ![Euro 2024 scouting report](reports/thumbnails/euro2024_scouting.png) | **1. Who he is:** overall score, his profile (best role) and fit for every role of his position, a pizza of his template (slice: percentile; box: his value), summary, 3 strengths and 2 weaknesses. **2. On the ball:** where he has the ball, progressive passes and carries, shots (or defending, or a keeper's distribution), and his 360 figures. **3. Form and comparison:** match by match, and the 5 most similar players with where each is better and weaker. **4. Full profile:** a verdict on every metric. |

The tournament report holds the cover (the best of each position and the shortlist), how to read it, the most significant players (the top 5 of each position), the ones to watch and the breakouts, then the full profiles of a shortlist of 13: the best of each position and the top 3 of each watch list.

**How players are judged** (`src/pitchline/reports/`):

- **Position** (`positions.py`): the one he played most minutes in, grouped into 7 families: goalkeeper (24 profiled), centre-back (58), full-back (51), central midfield (54; defensive and central midfielders together), attacking midfield (19), winger (31) and striker (28).
- **Template** (`templates.py`): 11 to 21 metrics per family, per 90 minutes and possession-adjusted where possible, grouped by skill (passing, carrying, receiving, creating, shooting, defending, pressing, aerial, goalkeeping). Percentiles are within the family. Success rates need 5 attempts and 360 rates 50 framed events.
- **Profile**: his best fit among 21 playing roles, 2 to 4 per family (for example deep-lying playmaker, ball-winner or box-to-box midfielder), each a weighted set of the family's metrics. Roles are rules, not clusters: with 19-58 players per family, clusters would be unstable and their labels arbitrary.
- **Overall score**: his average percentile on the family's quality measures (measures of style, such as long balls, aren't better or worse).
- **Similar players**: cosine similarity of z-scores within the family, so a starter and a substitute with the same style match.
- **Lists**: the most significant are each family's top 5 by overall score; *ones to watch* are the top 10% of a family on a team out before the semi-finals; *breakouts* the top quarter in only 180-450 minutes. StatsBomb's open data has no birth dates, so "to watch" can't mean young.

**The best of each position**, from the report: Thomas Strakosha (Albania, ball-playing keeper), Aymeric Laporte (Spain, carrying centre-back, the highest overall score at 73), Joshua Kimmich (Germany, defensive full-back), Vitinha (Portugal, box-to-box midfielder), Christoph Baumgartner (Austria, pressing 10), Ousmane Dembélé (France, wide creator) and Álvaro Morata (Spain, pressing forward). **Ones to watch** (14) are led by Mykola Matvienko (Ukraine), Joshua Kimmich and Vitinha; **breakouts** (35) by Mateo Kovačić (Croatia, 238 minutes), Ousmane Dembélé and Mykhailo Mudryk (Ukraine, 182 minutes). Profiles read as expected for players whose style is well known: Toni Kroos is a deep-lying playmaker (fit 87), most like Granit Xhaka; Kylian Mbappé an inside forward (92); Lamine Yamal a wide creator (80), most like Nico Williams.

## Validation
Besides checking that the tables agree with each other, `tests/test_public_figures.py` checks them against Euro 2024's public figures ([Wikipedia](https://en.wikipedia.org/wiki/UEFA_Euro_2024_statistics), credited to UEFA; checked 4 December 2026). Penalty shoot-outs are left out of every total, as in the sources. The pipeline reproduces:

- 51 matches between 24 teams, and 117 goals, 10 of them own goals
- the six joint top scorers on 3 goals: Kane, Mikautadze, Musiala, Gakpo, Schranz and Olmo
- the top assister: Lamine Yamal, with 4
- Spain's record: 7 matches, 7 wins, 15 goals scored and 4 conceded
- the final: Spain 2–1 England, its scorers to the minute (Williams 47', Palmer 73', Oyarzabal 86') and its bookings
- the three penalty shoot-outs and their winners
- the fastest goal: Nedim Bajrami, 23 seconds into Albania vs Italy

Known differences, none of them errors in the pipeline:

- **Penalties:** the public statistics give 11 awarded and 8 scored, but leave out Harry Kane's penalty in the semi-final against the Netherlands. The data has 12 and 9.
- **Assists:** they follow StatsBomb, which credits fewer passes than UEFA (UEFA also counts, for example, deflected passes), so only the top assister matches.
- **Fouls and cards:** counted differently by each source; StatsBomb records no cards shown to coaches or staff. Not compared.
