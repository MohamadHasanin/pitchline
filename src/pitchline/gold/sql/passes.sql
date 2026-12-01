-- One row per pass, for pass maps and progression: open-play passes and crosses plus passes
-- from set pieces (throw-ins, free kicks, corners, goal kicks). Locations are in the passing
-- team's frame (attacking left to right, goal centre at (105, 34)); a failed pass ends where
-- the ball was lost.
WITH following AS (  -- xT of the passing team's next 3 actions in the same possession
    SELECT
        *,
        sum(xt) OVER (
            PARTITION BY game_id, possession_id, team_id  -- the other team's touches skipped
            ORDER BY action_id
            ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING
        ) AS xt_following
    FROM actions
),
passes AS (
    SELECT
        *,
        sqrt(power(105 - start_x, 2) + power(34 - start_y, 2)) AS start_to_goal,
        sqrt(power(105 - end_x, 2) + power(34 - end_y, 2)) AS end_to_goal
    FROM following
    WHERE type_name IN (
        'pass', 'cross', 'throw_in', 'freekick_short', 'freekick_crossed',
        'corner_short', 'corner_crossed', 'goalkick'
    )
),
teams AS (SELECT DISTINCT match_id, team_id, team_name FROM lineups)
SELECT
    s.game_id,
    s.action_id,
    s.original_event_id AS event_id,
    s.period_id,
    s.time_seconds,
    s.team_id,
    t.team_name,
    s.player_id,
    coalesce(p.player_nickname, p.player_name) AS player_name,
    p.position_group AS player_position_group,  -- filter out 'Goalkeeper' in analysis
    s.start_x,
    s.start_y,
    s.end_x,
    s.end_y,
    sqrt(power(s.end_x - s.start_x, 2) + power(s.end_y - s.start_y, 2)) AS length,
    CASE  -- along the pitch, towards the opponent's goal; within 5 m either way is sideways
        WHEN s.end_x - s.start_x > 5 THEN 'forward'
        WHEN s.end_x - s.start_x < -5 THEN 'backward'
        ELSE 'sideways'
    END AS direction,
    s.type_name AS pass_type,
    s.type_name NOT IN ('pass', 'cross') AS from_set_piece,
    s.bodypart_name AS body_part,
    s.result_name AS result,  -- success, fail or offside
    s.result_name = 'success' AS is_complete,
    s.end_to_goal <= 0.75 * s.start_to_goal AS is_progressive,  -- at least 25% closer to goal
    s.xt,
    -- what the team did next: credits e.g. a back pass that sets up a forward move, which
    -- has negative xT itself; 0 when the possession ends with the pass
    coalesce(s.xt_following, 0) AS xt_following,
    s.vaep_value AS vaep,
    s.possession_id
FROM passes AS s
JOIN teams AS t ON t.match_id = s.game_id AND t.team_id = s.team_id
LEFT JOIN lineups AS p ON p.match_id = s.game_id AND p.player_id = s.player_id
ORDER BY s.game_id, s.action_id
