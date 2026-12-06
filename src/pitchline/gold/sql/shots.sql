-- One row per shot, for shot maps. Own goals aren't shots: they count for the other team.
-- Penalty shootout kicks are kept with period_id = 5; leave them out of match totals.
-- Locations are in the shooting team's frame (attacking left to right, goal at x = 105).
-- The 360 columns are missing when the shot has no usable freeze frame (see event_context).
WITH shots AS (
    SELECT *, json_extract_string(extra, '$.result') AS result  -- goal, saved, blocked, ...
    FROM events
    WHERE event_type = 'shot'
),
teams AS (SELECT DISTINCT match_id, team_id, team_name FROM lineups)
SELECT
    s.match_id AS game_id,
    s.event_id,
    s.period AS period_id,
    s.timestamp_s AS time_seconds,
    s.team_id,
    t.team_name,
    s.player_id,
    coalesce(p.player_nickname, p.player_name) AS player_name,
    p.position_group AS player_position_group,  -- filter out 'Goalkeeper' in analysis
    s.x,
    s.y,
    sqrt(power(105 - s.x, 2) + power(34 - s.y, 2)) AS distance_to_goal,  -- to the goal centre
    s.xg,
    s.body_part,
    coalesce(s.set_piece_type, 'open_play') AS shot_type,  -- or free_kick, penalty, corner_kick
    s.result,  -- goal, saved, blocked, off_target or post
    s.result = 'goal' AS is_goal,
    a.vaep_value AS vaep,  -- missing in the shootout
    a.possession_id,
    c.opponents_in_cone,  -- visible opponents, keeper included, between the ball and the posts
    c.nearest_opponent,  -- metres from the shooter: pressure on the shot
    c.keeper_x,  -- the opposing keeper, missing if not visible
    c.keeper_y
FROM shots AS s
JOIN teams AS t ON t.match_id = s.match_id AND t.team_id = s.team_id
LEFT JOIN lineups AS p ON p.match_id = s.match_id AND p.player_id = s.player_id
LEFT JOIN actions AS a ON a.game_id = s.match_id AND a.original_event_id = s.event_id
LEFT JOIN event_context AS c ON c.game_id = s.match_id AND c.event_id = s.event_id
WHERE s.result <> 'own_goal'
ORDER BY game_id, period_id, time_seconds
