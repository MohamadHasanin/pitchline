-- One row per team per match, for match reports. The penalty shootout (period 5) isn't
-- counted, so a match decided on penalties is a draw (D). Goals include the opponent's own
-- goals; possession share is each team's share of the time both teams had the ball.
-- Pressing and territory, in each team's own frame (attacking left to right, 105 m long):
--   PPDA: the opponent's open-play passes in their own 60% (their x < 63) per our tackle,
--     interception or foul in the same area (our x >= 42); lower = more intense pressing
--   field tilt: our share of both teams' open-play passes from the final third (x >= 70)
--   high turnovers: possessions won in open play with the first action 40 m or less from
--     the opponent's goal (x >= 65)
--   set-piece xG: shots in a possession started by a corner, free kick or throw-in, within
--     15 s of it (the delivery and the second ball); penalties have their own column
-- Shape out of possession, from 360 freeze frames (see event_context) of the opponent's
-- open-play events with the ball; missing when a match has none. Only visible players count:
--   defensive line height: metres from our goal line to our back line (the mean of our 4
--     deepest outfield players)
--   defenders near ball: our outfield players within 15 m of the ball
--   team length and width: our deepest to highest and widest apart outfield players, from
--     frames that show all 10 only (about a third), so a stretched team, which the camera
--     rarely sees whole, looks more compact than it is
--   pressing distance: metres from our presser to the ball carrier, on our pressures
WITH sides AS (  -- every match twice: once from each team's side
    SELECT match_id AS game_id, match_date, stage, home_team_id AS team_id,
        away_team_id AS opponent_id, true AS is_home
    FROM matches
    UNION ALL
    SELECT match_id, match_date, stage, away_team_id, home_team_id, false
    FROM matches
),
teams AS (SELECT DISTINCT match_id, team_id, team_name FROM lineups),
acts AS (
    SELECT
        a.*,
        e.xg,  -- StatsBomb's, on shots only
        json_extract_string(e.extra, '$.play_pattern') AS play_pattern,
        a.type_name IN (
            'pass', 'cross', 'throw_in', 'freekick_short', 'freekick_crossed',
            'corner_short', 'corner_crossed', 'goalkick'
        ) AS is_pass,  -- same pass types as passes.sql
        a.type_name IN ('shot', 'shot_penalty', 'shot_freekick') AS is_shot
    FROM actions AS a
    LEFT JOIN events AS e ON e.match_id = a.game_id AND e.event_id = a.original_event_id
    WHERE a.period_id < 5
),
totals AS (  -- what each team did itself
    SELECT
        game_id,
        team_id,
        count(*) FILTER (is_shot) AS shots,
        count(*) FILTER (is_shot AND result_name = 'success') AS goals,
        count(*) FILTER (result_name = 'owngoal') AS own_goals,  -- count for the opponent
        coalesce(sum(xg) FILTER (is_shot), 0) AS xg,
        coalesce(sum(xg) FILTER (is_shot AND type_name <> 'shot_penalty'), 0) AS npxg,
        count(*) FILTER (type_name = 'shot_penalty') AS penalties,
        count(*) FILTER (type_name = 'shot_penalty' AND result_name = 'success')
            AS penalties_scored,
        count(*) FILTER (type_name = 'foul') AS fouls_committed,
        count(*) FILTER (type_name IN ('pass', 'cross') AND start_x < 63) AS passes_own_60,
        count(*) FILTER (type_name IN ('tackle', 'interception', 'foul') AND start_x >= 42)
            AS defensive_actions_high,
        count(*) FILTER (type_name IN ('pass', 'cross') AND start_x >= 70) AS final_third_passes,
        count(*) FILTER (is_pass) AS passes,
        count(*) FILTER (is_pass AND result_name = 'success') AS passes_completed,
        sum(xt) AS xt,
        sum(vaep_value) AS vaep
    FROM acts
    GROUP BY game_id, team_id
),
spells AS (  -- the team's possessions with at least one action of its own
    SELECT
        game_id,
        team_id,
        count(*) AS possessions,
        sum(duration) AS possession_seconds,
        count(*) FILTER (end_type IN ('shot', 'goal')) AS possessions_ending_in_shot
    FROM possessions
    WHERE period_id < 5 AND n_actions > 0
    GROUP BY game_id, team_id
),
cards AS (  -- every card shown to the team, players on the bench included
    SELECT
        match_id AS game_id,
        team_id,
        -- every yellow shown, a second yellow included; every sending-off, straight or not
        count(*) FILTER (card IN ('first_yellow', 'second_yellow')) AS yellow_cards,
        count(*) FILTER (card IN ('red', 'second_yellow')) AS red_cards
    FROM (
        SELECT *, json_extract_string(extra, '$.card') AS card
        FROM events
        WHERE event_type = 'card' AND period < 5
    )
    GROUP BY match_id, team_id
),
extra AS (  -- from events_extra: fouls won, offsides, pressing
    SELECT
        game_id,
        team_id,
        count(*) FILTER (event_type = 'foul_won') AS fouls_won,
        count(*) FILTER (event_type = 'offside') AS offsides,
        count(*) FILTER (event_type = 'pressure') AS pressures,
        count(*) FILTER (event_type = 'pressure' AND counterpress) AS counterpressures
    FROM events_extra
    WHERE period_id < 5
    GROUP BY game_id, team_id
),
shot_phases AS (  -- each shot's xG, split into penalty, set piece or open play
    SELECT
        a.game_id,
        a.team_id,
        a.xg,
        CASE
            WHEN a.type_name = 'shot_penalty' THEN 'penalty'
            WHEN a.play_pattern IN ('from_corner', 'from_free_kick', 'from_throw_in')
                AND a.time_seconds - p.start_time <= 15 THEN 'set_piece'
            ELSE 'open_play'
        END AS phase
    FROM acts AS a
    -- the restart is the team's first action of the possession (none: the other team's)
    LEFT JOIN possessions AS p
        ON p.game_id = a.game_id AND p.possession_id = a.possession_id AND p.team_id = a.team_id
    WHERE a.is_shot
),
phases AS (
    SELECT
        game_id,
        team_id,
        coalesce(sum(xg) FILTER (phase = 'open_play'), 0) AS open_play_xg,
        coalesce(sum(xg) FILTER (phase = 'set_piece'), 0) AS set_piece_xg,
        coalesce(sum(xg) FILTER (phase = 'penalty'), 0) AS penalty_xg
    FROM shot_phases
    GROUP BY game_id, team_id
),
starts AS (  -- each possession's first action by the team in possession
    SELECT
        game_id,
        possession_id,
        team_id,
        arg_min(type_name, action_id) AS first_type,
        arg_min(start_x, action_id) AS first_x
    FROM actions
    WHERE period_id < 5 AND team_id = possession_team_id
    GROUP BY game_id, possession_id, team_id
),
turnovers AS (  -- won high in open play: not started by a restart
    SELECT
        s.game_id,
        s.team_id,
        count(*) AS high_turnovers,
        count(*) FILTER (p.end_type IN ('shot', 'goal')) AS high_turnovers_ending_in_shot
    FROM starts AS s
    JOIN possessions AS p ON p.game_id = s.game_id AND p.possession_id = s.possession_id
    WHERE s.first_x >= 65
        AND s.first_type NOT IN (
            'throw_in', 'freekick_short', 'freekick_crossed', 'corner_short', 'corner_crossed',
            'goalkick', 'shot_freekick', 'shot_penalty'
        )
    GROUP BY s.game_id, s.team_id
),
shape AS (  -- the defending team's shape, seen in the frames of the team on the ball
    SELECT
        e.match_id AS game_id,
        e.team_id AS attacking_team_id,
        avg(105 - c.defensive_line_x) AS defensive_line_height,  -- into the defenders' frame
        avg(c.opponents_near_ball) AS defenders_near_ball,
        avg(c.opponents_length) AS team_length,
        avg(c.opponents_width) AS team_width
    FROM events AS e
    JOIN event_context AS c ON c.game_id = e.match_id AND c.event_id = e.event_id
    WHERE e.period < 5 AND e.team_id = e.possession_team_id AND e.set_piece_type IS NULL
    GROUP BY e.match_id, e.team_id
),
pressing AS (
    SELECT e.match_id AS game_id, e.team_id, avg(c.nearest_opponent) AS pressing_distance
    FROM events AS e
    JOIN event_context AS c ON c.game_id = e.match_id AND c.event_id = e.event_id
    WHERE e.period < 5 AND e.event_type = 'pressure'
    GROUP BY e.match_id, e.team_id
)
SELECT
    s.game_id,
    s.match_date,
    s.stage,
    s.team_id,
    t.team_name,
    s.opponent_id,
    o.team_name AS opponent_name,
    s.is_home,
    us.goals + them.own_goals AS goals_for,
    them.goals + us.own_goals AS goals_against,
    CASE
        WHEN goals_for > goals_against THEN 'W'
        WHEN goals_for = goals_against THEN 'D'
        ELSE 'L'
    END AS result,
    us.xg AS xg_for,
    them.xg AS xg_against,
    us.npxg,
    coalesce(ph.open_play_xg, 0) AS open_play_xg,
    coalesce(ph.set_piece_xg, 0) AS set_piece_xg,
    coalesce(ph.penalty_xg, 0) AS penalty_xg,
    us.shots,
    us.penalties,
    us.penalties_scored,
    us.fouls_committed,
    coalesce(x.fouls_won, 0) AS fouls_won,
    coalesce(x.offsides, 0) AS offsides,
    coalesce(k.yellow_cards, 0) AS yellow_cards,
    coalesce(k.red_cards, 0) AS red_cards,
    p.possessions,
    p.possession_seconds / (p.possession_seconds + q.possession_seconds) AS possession_share,
    p.possessions_ending_in_shot,
    us.passes,
    us.passes_completed / nullif(us.passes, 0) AS pass_completion,
    us.xt,
    us.vaep,
    coalesce(x.pressures, 0) AS pressures,
    coalesce(x.counterpressures, 0) AS counterpressures,
    them.passes_own_60 / nullif(us.defensive_actions_high, 0) AS ppda,
    us.final_third_passes / nullif(us.final_third_passes + them.final_third_passes, 0)
        AS field_tilt,
    coalesce(h.high_turnovers, 0) AS high_turnovers,
    coalesce(h.high_turnovers_ending_in_shot, 0) AS high_turnovers_ending_in_shot,
    sh.defensive_line_height,
    sh.defenders_near_ball,
    sh.team_length,
    sh.team_width,
    pr.pressing_distance
FROM sides AS s
JOIN teams AS t ON t.match_id = s.game_id AND t.team_id = s.team_id
JOIN teams AS o ON o.match_id = s.game_id AND o.team_id = s.opponent_id
JOIN totals AS us ON us.game_id = s.game_id AND us.team_id = s.team_id
JOIN totals AS them ON them.game_id = s.game_id AND them.team_id = s.opponent_id
JOIN spells AS p ON p.game_id = s.game_id AND p.team_id = s.team_id
JOIN spells AS q ON q.game_id = s.game_id AND q.team_id = s.opponent_id
LEFT JOIN cards AS k ON k.game_id = s.game_id AND k.team_id = s.team_id
LEFT JOIN extra AS x ON x.game_id = s.game_id AND x.team_id = s.team_id
LEFT JOIN phases AS ph ON ph.game_id = s.game_id AND ph.team_id = s.team_id
LEFT JOIN turnovers AS h ON h.game_id = s.game_id AND h.team_id = s.team_id
LEFT JOIN shape AS sh ON sh.game_id = s.game_id AND sh.attacking_team_id = s.opponent_id
LEFT JOIN pressing AS pr ON pr.game_id = s.game_id AND pr.team_id = s.team_id
ORDER BY s.match_date, s.game_id, s.is_home DESC
