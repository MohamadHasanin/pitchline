-- One row per pass, for pass maps and progression: open-play passes and crosses plus passes
-- from set pieces (throw-ins, free kicks, corners, goal kicks). Locations are in the passing
-- team's frame (attacking left to right, goal centre at (105, 34)); a failed pass ends where
-- the ball was lost. The 360 columns are missing when the pass has no usable freeze frame
-- (see event_context).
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
teams AS (SELECT DISTINCT match_id, team_id, team_name FROM lineups),
assists AS (  -- StatsBomb's assist flag on the pass: 'goal' or 'shot'
    SELECT match_id, event_id, json_extract_string(extra, '$.assist') AS assist
    FROM events
    WHERE event_type = 'pass'
),
set_up AS (  -- the xG of the shot each key pass set up (each shot names its key pass)
    SELECT match_id, json_extract_string(extra, '$.key_pass_id') AS event_id, xg
    FROM events
    WHERE event_type = 'shot' AND json_extract_string(extra, '$.key_pass_id') IS NOT NULL
)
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
    -- final third: the last 35 m (x >= 70); box: the opponent's penalty area,
    -- 16.5 m deep and 40.32 m wide (x >= 88.5, 13.84 <= y <= 54.16)
    s.start_x < 70 AND s.end_x >= 70 AS into_final_third,
    NOT (s.start_x >= 88.5 AND s.start_y BETWEEN 13.84 AND 54.16)
        AND (s.end_x >= 88.5 AND s.end_y BETWEEN 13.84 AND 54.16) AS into_box,
    sqrt(power(s.end_x - s.start_x, 2) + power(s.end_y - s.start_y, 2)) >= 32 AS is_long_ball,
    s.xt,
    -- what the team did next: credits e.g. a back pass that sets up a forward move, which
    -- has negative xT itself; 0 when the possession ends with the pass
    coalesce(s.xt_following, 0) AS xt_following,
    s.vaep_value AS vaep,
    coalesce(a.assist = 'goal', false) AS is_assist,  -- set up a goal
    a.assist IS NOT NULL AS is_key_pass,  -- set up a shot, goals included
    coalesce(u.xg, 0) AS xa,  -- expected assists: the xG of the shot it set up
    s.possession_id,
    -- opponents between the ball and the goal at the start, behind it at the end (packing)
    c.opponents_bypassed,
    -- a completed open-play pass that bypasses 3 or more opponents
    CASE WHEN c.opponents_bypassed IS NOT NULL THEN
        s.type_name IN ('pass', 'cross') AND s.result_name = 'success'
        AND c.opponents_bypassed >= 3
    END AS is_line_breaking
FROM passes AS s
JOIN teams AS t ON t.match_id = s.game_id AND t.team_id = s.team_id
LEFT JOIN lineups AS p ON p.match_id = s.game_id AND p.player_id = s.player_id
LEFT JOIN assists AS a ON a.match_id = s.game_id AND a.event_id = s.original_event_id
LEFT JOIN set_up AS u ON u.match_id = s.game_id AND u.event_id = s.original_event_id
LEFT JOIN event_context AS c ON c.game_id = s.game_id AND c.event_id = s.original_event_id
ORDER BY s.game_id, s.action_id
