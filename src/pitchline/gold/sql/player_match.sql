-- One row per player per match they played in, for scouting: minutes and position from the
-- lineups, totals from the player's SPADL actions. The penalty shootout (period 5) isn't
-- counted, as in the score. Divide by minutes / 90 for per-90 figures; leave out
-- position_group = 'Goalkeeper' when comparing outfield players.
WITH acts AS (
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
totals AS (
    SELECT
        game_id,
        player_id,
        count(*) AS actions,
        count(*) FILTER (is_pass) AS passes,
        count(*) FILTER (is_pass AND result_name = 'success') AS passes_completed,
        count(*) FILTER (is_pass AND result_name = 'success' AND is_progressive)
            AS progressive_passes,
        count(*) FILTER (is_shot) AS shots,
        count(*) FILTER (is_shot AND result_name = 'success') AS goals,  -- own goals aren't
        coalesce(sum(xg) FILTER (is_shot), 0) AS xg,
        -- defensive actions, won or lost: ground duels (tackles), interceptions, clearances
        count(*) FILTER (type_name = 'tackle') AS tackles,
        count(*) FILTER (type_name = 'interception') AS interceptions,
        count(*) FILTER (type_name = 'clearance') AS clearances,
        -- goalkeeping: saves (smothers included), claims, punches, pick-ups
        count(*) FILTER (type_name = 'keeper_save') AS saves,
        count(*) FILTER (type_name = 'keeper_claim') AS claims,
        count(*) FILTER (type_name = 'keeper_punch') AS punches,
        count(*) FILTER (type_name = 'keeper_pick_up') AS pick_ups,
        sum(xt) AS xt,
        sum(offensive_value) AS offensive_vaep,
        sum(defensive_value) AS defensive_vaep,
        sum(vaep_value) AS vaep
    FROM acts
    GROUP BY game_id, player_id
),
conceded AS (  -- goals from the opponent's shots while the player was on the pitch
    SELECT l.match_id AS game_id, l.player_id, count(*) AS goals_conceded
    FROM lineups AS l
    JOIN acts AS g
        ON g.game_id = l.match_id
        AND g.team_id <> l.team_id
        AND g.is_shot
        AND g.result_name = 'success'  -- own goals aren't counted: no save was possible
        -- on or after coming on, and on or before going off (period, then seconds)
        AND (g.period_id > l.start_period
            OR (g.period_id = l.start_period AND g.time_seconds >= l.start_seconds))
        AND (g.period_id < l.end_period
            OR (g.period_id = l.end_period AND g.time_seconds <= l.end_seconds))
    GROUP BY l.match_id, l.player_id
)
SELECT
    l.match_id AS game_id,
    l.team_id,
    l.team_name,
    l.player_id,
    coalesce(l.player_nickname, l.player_name) AS player_name,
    l.position,
    l.position_group,
    l.starter,
    l.minutes,
    coalesce(t.actions, 0) AS actions,
    coalesce(t.passes, 0) AS passes,
    coalesce(t.passes_completed, 0) AS passes_completed,
    t.passes_completed / nullif(t.passes, 0) AS pass_completion,  -- missing with no passes
    coalesce(t.progressive_passes, 0) AS progressive_passes,
    coalesce(t.shots, 0) AS shots,
    coalesce(t.goals, 0) AS goals,
    coalesce(t.xg, 0) AS xg,
    coalesce(t.tackles, 0) AS tackles,
    coalesce(t.interceptions, 0) AS interceptions,
    coalesce(t.clearances, 0) AS clearances,
    coalesce(t.saves, 0) AS saves,
    coalesce(t.claims, 0) AS claims,
    coalesce(t.punches, 0) AS punches,
    coalesce(t.pick_ups, 0) AS pick_ups,
    coalesce(c.goals_conceded, 0) AS goals_conceded,
    coalesce(t.xt, 0) AS xt,
    coalesce(t.offensive_vaep, 0) AS offensive_vaep,
    coalesce(t.defensive_vaep, 0) AS defensive_vaep,
    coalesce(t.vaep, 0) AS vaep
FROM lineups AS l
LEFT JOIN totals AS t ON t.game_id = l.match_id AND t.player_id = l.player_id
LEFT JOIN conceded AS c ON c.game_id = l.match_id AND c.player_id = l.player_id
ORDER BY game_id, team_id, starter DESC, minutes DESC
