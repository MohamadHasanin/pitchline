# pitchline
Football analytics pipeline: raw event data → canonical schema → match and scouting reports. First use case: Euro 2024 (StatsBomb open data).

## Data sources and credits
- **Event data:** [StatsBomb open data](https://github.com/statsbomb/open-data), Euro 2024. Every chart and report credits StatsBomb as the data source, as their user agreement requires.
- **xT grid:** Karun Singh, ["Introducing Expected Threat (xT)"](https://karun.in/blog/expected-threat.html). The published 12 × 8 grid, fitted on the 2017/18 Premier League season, is stored unchanged in `src/pitchline/metrics/xt_grid.json`.
- **SPADL vocabulary:** action types, results and body parts follow [socceraction](https://github.com/ML-KULeuven/socceraction) (MIT licence), from Decroos et al., "Actions Speak Louder than Goals: Valuing Player Actions in Soccer" (KDD 2019).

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
