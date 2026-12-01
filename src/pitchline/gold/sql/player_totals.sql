-- One row per player over all their matches, for scouting: raw and possession-adjusted
-- figures per 90 minutes. The penalty shootout (period 5) isn't counted.
-- Possession adjustment, per match before summing, as if the match had been 50/50:
--   attacking counts (not VAEP, which already reflects the situation) x 0.5 / own share
--   defensive counts x 0.5 / the opponent's share
WITH acts AS (  -- as in player_match.sql
    SELECT
        a.*,
        e.xg,  -- StatsBomb's, on shots only
        a.type_name IN (
            'pass', 'cross', 'throw_in', 'freekick_short', 'freekick_crossed',
            'corner_short', 'corner_crossed', 'goalkick'
        ) AS is_pass,  -- same pass types as passes.sql
        a.type_name IN ('shot', 'shot_penalty', 'shot_freekick') AS is_shot,
        -- progressive as in passes.sql: at least 25% closer to the goal centre (105, 34)
        sqrt(power(105 - a.end_x, 2) + power(34 - a.end_y, 2))
            <= 0.75 * sqrt(power(105 - a.start_x, 2) + power(34 - a.start_y, 2)) AS is_progressive
    FROM actions AS a
    LEFT JOIN events AS e ON e.match_id = a.game_id AND e.event_id = a.original_event_id
    WHERE a.period_id < 5
),
totals AS (  -- per player per match, as in player_match.sql
    SELECT
        game_id,
        player_id,
        count(*) FILTER (is_shot AND result_name = 'success') AS goals,
        coalesce(sum(xg) FILTER (is_shot), 0) AS xg,
        count(*) FILTER (is_shot) AS shots,
        count(*) FILTER (is_pass) AS passes,
        count(*) FILTER (is_pass AND result_name = 'success') AS passes_completed,
        count(*) FILTER (is_pass AND result_name = 'success' AND is_progressive)
            AS progressive_passes,
        sum(xt) AS xt,
        sum(offensive_value) AS offensive_vaep,
        sum(defensive_value) AS defensive_vaep,
        sum(vaep_value) AS vaep,
        count(*) FILTER (type_name = 'tackle') AS tackles,
        count(*) FILTER (type_name = 'interception') AS interceptions,
        count(*) FILTER (type_name = 'clearance') AS clearances
    FROM acts
    GROUP BY game_id, player_id
),
shares AS (  -- each team's share of the time either team had the ball, as in team_match.sql
    SELECT
        game_id,
        team_id,
        sum(duration) / sum(sum(duration)) OVER (PARTITION BY game_id) AS own_share
    FROM possessions
    WHERE period_id < 5 AND n_actions > 0
    GROUP BY game_id, team_id
),
per_match AS (  -- every appearance, with the match's adjustment factors
    SELECT
        l.match_id AS game_id,
        l.team_id,
        l.player_id,
        l.position_group,
        l.minutes,
        s.own_share,
        0.5 / s.own_share AS attack_factor,
        0.5 / (1 - s.own_share) AS defence_factor,
        t.* EXCLUDE (game_id, player_id)
    FROM lineups AS l
    JOIN shares AS s ON s.game_id = l.match_id AND s.team_id = l.team_id
    LEFT JOIN totals AS t ON t.game_id = l.match_id AND t.player_id = l.player_id
)
SELECT * FROM per_match  -- step 2 only: the per-player summary replaces this in step 3
ORDER BY game_id, team_id, player_id
