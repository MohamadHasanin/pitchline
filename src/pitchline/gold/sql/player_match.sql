-- One row per player per match they played in, for scouting: minutes and position from the
-- lineups, totals from the player's SPADL actions. The penalty shootout (period 5) isn't
-- counted, as in the score. Divide by minutes / 90 for per-90 figures; leave out
-- position_group = 'Goalkeeper' when comparing outfield players.
WITH acts AS (
    SELECT
        a.*,
        e.xg,  -- StatsBomb's, on shots only
        json_extract_string(e.extra, '$.assist') AS assist,  -- StatsBomb's: 'goal' or 'shot'
        u.xa,  -- the xG of the shot this pass set up, as in passes.sql
        a.type_name IN (
            'pass', 'cross', 'throw_in', 'freekick_short', 'freekick_crossed',
            'corner_short', 'corner_crossed', 'goalkick'
        ) AS is_pass,  -- same pass types as passes.sql
        a.type_name IN ('shot', 'shot_penalty', 'shot_freekick') AS is_shot,
        -- progressive as in passes.sql: at least 25% closer to the goal centre (105, 34)
        sqrt(power(105 - a.end_x, 2) + power(34 - a.end_y, 2))
            <= 0.75 * sqrt(power(105 - a.start_x, 2) + power(34 - a.start_y, 2)) AS is_progressive,
        -- as in passes.sql: final third x >= 70; the opponent's box x >= 88.5, y 13.84-54.16
        a.start_x < 70 AND a.end_x >= 70 AS to_final_third,
        a.start_x >= 88.5 AND a.start_y BETWEEN 13.84 AND 54.16 AS starts_in_box,
        a.end_x >= 88.5 AND a.end_y BETWEEN 13.84 AND 54.16 AS ends_in_box,
        sqrt(power(a.end_x - a.start_x, 2) + power(a.end_y - a.start_y, 2)) AS distance,
        -- open-play back pass, as direction = 'backward' in passes.sql (more than 5 m back)
        a.type_name IN ('pass', 'cross') AND a.end_x - a.start_x < -5 AS is_back_pass,
        -- xT of the team's next 3 actions in the possession, as xt_following in passes.sql
        coalesce(sum(a.xt) OVER (
            PARTITION BY a.game_id, a.possession_id, a.team_id
            ORDER BY a.action_id
            ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING
        ), 0) AS xt_following,
        -- key pass: a pass the team's next action shoots from, or the receiver carries the
        -- ball and then shoots (SPADL records his carry as an action in between)
        a.type_name IN (
            'pass', 'cross', 'throw_in', 'freekick_short', 'freekick_crossed',
            'corner_short', 'corner_crossed', 'goalkick'
        ) AND coalesce(
            lead(a.type_name IN ('shot', 'shot_penalty', 'shot_freekick'), 1) OVER team_moves
            OR (
                lead(a.type_name, 1) OVER team_moves = 'dribble'
                AND lead(a.type_name IN ('shot', 'shot_penalty', 'shot_freekick'), 2)
                    OVER team_moves
                AND lead(a.player_id, 1) OVER team_moves = lead(a.player_id, 2) OVER team_moves
            ),
            false
        ) AS is_key_pass,
        c.opponents_bypassed  -- missing when the action has no usable freeze frame
    FROM actions AS a
    LEFT JOIN events AS e ON e.match_id = a.game_id AND e.event_id = a.original_event_id
    LEFT JOIN event_context AS c
        ON c.game_id = a.game_id AND c.event_id = a.original_event_id
    LEFT JOIN (  -- each shot names the pass that set it up
        SELECT match_id, json_extract_string(extra, '$.key_pass_id') AS pass_id, xg AS xa
        FROM events
        WHERE event_type = 'shot' AND json_extract_string(extra, '$.key_pass_id') IS NOT NULL
    ) AS u ON u.match_id = a.game_id AND u.pass_id = a.original_event_id
    WHERE a.period_id < 5
    WINDOW team_moves AS (PARTITION BY a.game_id, a.possession_id, a.team_id ORDER BY a.action_id)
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
        count(*) FILTER (is_back_pass) AS backward_passes,
        count(*) FILTER (is_back_pass AND result_name = 'success') AS backward_passes_completed,
        -- what the team did right after his completed back passes
        coalesce(sum(xt_following) FILTER (is_back_pass AND result_name = 'success'), 0)
            AS backward_xt_following,
        count(*) FILTER (is_shot) AS shots,
        count(*) FILTER (is_shot AND result_name = 'success') AS goals,  -- own goals aren't
        coalesce(sum(xg) FILTER (is_shot), 0) AS xg,
        -- without penalties (the shootout is already left out)
        count(*) FILTER (is_shot AND type_name <> 'shot_penalty' AND result_name = 'success')
            AS npg,
        coalesce(sum(xg) FILTER (is_shot AND type_name <> 'shot_penalty'), 0) AS npxg,
        count(*) FILTER (type_name = 'shot_penalty') AS penalties,
        count(*) FILTER (type_name = 'shot_penalty' AND result_name = 'success')
            AS penalties_scored,
        count(*) FILTER (type_name = 'take_on') AS take_ons,
        count(*) FILTER (type_name = 'take_on' AND result_name = 'success') AS take_ons_completed,
        -- carries (SPADL dribbles): progressive by the passes' 25% rule, and metres covered
        count(*) FILTER (type_name = 'dribble' AND is_progressive) AS progressive_carries,
        coalesce(sum(distance) FILTER (type_name = 'dribble'), 0) AS carry_distance,
        -- completed passes of every type, as in passes.sql
        count(*) FILTER (is_pass AND result_name = 'success' AND to_final_third)
            AS passes_into_final_third,
        count(*) FILTER (is_pass AND result_name = 'success' AND NOT starts_in_box AND ends_in_box)
            AS passes_into_box,
        count(*) FILTER (type_name = 'cross' AND result_name = 'success') AS crosses_completed,
        count(*) FILTER (is_pass AND distance >= 32) AS long_balls,
        count(*) FILTER (is_pass AND distance >= 32 AND result_name = 'success')
            AS long_balls_completed,
        count(*) FILTER (starts_in_box) AS touches_in_box,  -- his actions in the opponent's box
        count(*) FILTER (assist = 'goal') AS assists,
        count(*) FILTER (assist IS NOT NULL) AS key_passes,  -- set up a shot, goals included
        coalesce(sum(xa), 0) AS xa,
        -- defensive actions, won or lost: ground duels (tackles), interceptions, clearances
        count(*) FILTER (type_name = 'tackle') AS tackles,
        count(*) FILTER (type_name = 'interception') AS interceptions,
        count(*) FILTER (type_name = 'clearance') AS clearances,
        count(*) FILTER (type_name = 'foul') AS fouls_committed,
        -- miscontrols; SPADL also files own goals as bad touches, which aren't counted here
        count(*) FILTER (type_name = 'bad_touch' AND result_name <> 'owngoal') AS bad_touches,
        -- goalkeeping: saves (smothers included), claims, punches, pick-ups
        count(*) FILTER (type_name = 'keeper_save') AS saves,
        count(*) FILTER (type_name = 'keeper_claim') AS claims,
        count(*) FILTER (type_name = 'keeper_punch') AS punches,
        count(*) FILTER (type_name = 'keeper_pick_up') AS pick_ups,
        -- 360: passes with a usable freeze frame (rates divide by framed_passes); bypassed
        -- opponents as Hudl StatsBomb's Players Bypassed, split into passes and carries
        count(*) FILTER (is_pass AND opponents_bypassed IS NOT NULL) AS framed_passes,
        coalesce(sum(opponents_bypassed) FILTER (is_pass AND result_name = 'success'), 0)
            AS opponents_bypassed_by_passes,  -- by his completed passes
        -- carries (SPADL dribbles) with a usable freeze frame, and those they bypassed
        count(*) FILTER (type_name = 'dribble' AND opponents_bypassed IS NOT NULL)
            AS framed_carries,
        coalesce(
            sum(opponents_bypassed) FILTER (type_name = 'dribble' AND result_name = 'success'), 0
        ) AS opponents_bypassed_by_carries,
        -- as is_line_breaking in passes.sql: completed, open play, 3 or more bypassed
        count(*) FILTER (
            type_name IN ('pass', 'cross') AND result_name = 'success' AND opponents_bypassed >= 3
        ) AS line_breaking_passes,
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
),
possession_xg AS (  -- xG of each team's shots in each possession
    SELECT game_id, possession_id, team_id, sum(xg) AS xg
    FROM acts
    WHERE is_shot
    GROUP BY game_id, possession_id, team_id
),
finishing AS (  -- the shot, the key pass, and a carry straight into the player's own one
    SELECT
        game_id,
        action_id,
        is_shot OR is_key_pass OR coalesce(
            type_name = 'dribble'
            AND lead(player_id) OVER team_moves = player_id
            AND lead(is_shot OR is_key_pass) OVER team_moves,
            false
        ) AS is_finishing
    FROM acts
    WINDOW team_moves AS (PARTITION BY game_id, possession_id, team_id ORDER BY action_id)
),
involvement AS (  -- the possessions each player took part in, for his team
    SELECT
        a.game_id,
        a.possession_id,
        a.team_id,
        a.player_id,
        bool_or(NOT f.is_finishing) AS in_buildup  -- did more than finish or set up the shot
    FROM acts AS a
    JOIN finishing AS f ON f.game_id = a.game_id AND f.action_id = a.action_id
    GROUP BY a.game_id, a.possession_id, a.team_id, a.player_id
),
chains AS (  -- xG chain: all of them; buildup: not those where he only finished or set up
    SELECT
        i.game_id,
        i.player_id,
        sum(x.xg) AS xg_chain,
        coalesce(sum(x.xg) FILTER (i.in_buildup), 0) AS xg_buildup
    FROM involvement AS i
    JOIN possession_xg AS x
        ON x.game_id = i.game_id AND x.possession_id = i.possession_id AND x.team_id = i.team_id
    GROUP BY i.game_id, i.player_id
),
cards AS (  -- the cards each player was shown
    SELECT
        match_id AS game_id,
        player_id,
        -- every yellow shown, a second yellow included; every sending-off, straight or not
        count(*) FILTER (card IN ('first_yellow', 'second_yellow')) AS yellow_cards,
        count(*) FILTER (card IN ('red', 'second_yellow')) AS red_cards
    FROM (
        SELECT *, json_extract_string(extra, '$.card') AS card
        FROM events
        WHERE event_type = 'card' AND period < 5
    )
    GROUP BY match_id, player_id
),
duties AS (  -- from events_extra: duels in the air, losing the ball, winning it back, pressing
    SELECT
        game_id,
        player_id,
        count(*) FILTER (event_type = 'aerial_duel' AND won) AS aerials_won,
        count(*) FILTER (event_type = 'aerial_duel' AND NOT won) AS aerials_lost,
        count(*) FILTER (event_type = 'foul_won') AS fouls_won,
        count(*) FILTER (event_type = 'offside') AS offsides,  -- the player caught
        count(*) FILTER (event_type = 'dispossessed') AS dispossessed,  -- tackled
        count(*) FILTER (event_type = 'recovery') AS recoveries,
        count(*) FILTER (event_type = 'pressure') AS pressures,
        -- within 5 s of his team losing the ball
        count(*) FILTER (event_type = 'pressure' AND counterpress) AS counterpressures
    FROM events_extra
    WHERE period_id < 5
    GROUP BY game_id, player_id
),
receipts AS (  -- 360: the ball receipts with a usable freeze frame
    SELECT
        e.match_id AS game_id,
        e.player_id,
        count(*) AS framed_receipts,
        count(*) FILTER (c.nearest_opponent <= 3) AS receipts_under_pressure,  -- within 3 m
        -- between the lines: in front of their back line, with at most one more outfield
        -- opponent nearer the goal than the ball, and at least 2 behind it, so their midfield
        -- is behind him. Only visible players count, so a line out of the camera's view
        -- makes it false: it can miss receipts (about 1-2%) but never adds one.
        count(*) FILTER (
            e.x < c.defensive_line_x AND c.opponents_goal_side <= 5 AND c.opponents_behind >= 2
        ) AS receipts_between_lines,
        -- metres to the nearest opponent, summed: divide by framed_receipts for the mean
        -- (a receipt with no opponent in view adds nothing)
        coalesce(sum(c.nearest_opponent), 0) AS receipt_space
    FROM events AS e
    JOIN event_context AS c ON c.game_id = e.match_id AND c.event_id = e.event_id
    WHERE json_extract_string(e.extra, '$.type') = 'Ball Receipt*' AND e.period < 5
    GROUP BY e.match_id, e.player_id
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
    coalesce(t.backward_passes, 0) AS backward_passes,  -- open play only
    coalesce(t.backward_passes_completed, 0) AS backward_passes_completed,
    t.backward_passes_completed / nullif(t.backward_passes, 0) AS backward_pass_completion,
    coalesce(t.backward_xt_following, 0) AS backward_xt_following,
    coalesce(t.shots, 0) AS shots,
    coalesce(t.goals, 0) AS goals,
    coalesce(t.xg, 0) AS xg,
    coalesce(t.npg, 0) AS npg,
    coalesce(t.npxg, 0) AS npxg,
    coalesce(t.penalties, 0) AS penalties,
    coalesce(t.penalties_scored, 0) AS penalties_scored,
    coalesce(t.take_ons, 0) AS take_ons,
    coalesce(t.take_ons_completed, 0) AS take_ons_completed,
    coalesce(t.progressive_carries, 0) AS progressive_carries,
    coalesce(t.carry_distance, 0) AS carry_distance,  -- metres
    coalesce(t.passes_into_final_third, 0) AS passes_into_final_third,  -- completed
    coalesce(t.passes_into_box, 0) AS passes_into_box,  -- completed
    coalesce(t.crosses_completed, 0) AS crosses_completed,
    coalesce(t.long_balls, 0) AS long_balls,  -- 32 m or more
    coalesce(t.long_balls_completed, 0) AS long_balls_completed,
    coalesce(t.touches_in_box, 0) AS touches_in_box,
    coalesce(t.assists, 0) AS assists,
    coalesce(t.key_passes, 0) AS key_passes,
    coalesce(t.xa, 0) AS xa,  -- expected assists
    coalesce(ch.xg_chain, 0) AS xg_chain,  -- xG of the team's possessions he took part in
    coalesce(ch.xg_buildup, 0) AS xg_buildup,  -- same, without shot / key pass only ones
    coalesce(t.tackles, 0) AS tackles,
    coalesce(t.interceptions, 0) AS interceptions,
    coalesce(t.clearances, 0) AS clearances,
    coalesce(t.saves, 0) AS saves,
    coalesce(t.claims, 0) AS claims,
    coalesce(t.punches, 0) AS punches,
    coalesce(t.pick_ups, 0) AS pick_ups,
    coalesce(c.goals_conceded, 0) AS goals_conceded,
    coalesce(k.yellow_cards, 0) AS yellow_cards,
    coalesce(k.red_cards, 0) AS red_cards,
    coalesce(d.aerials_won, 0) AS aerials_won,
    coalesce(d.aerials_lost, 0) AS aerials_lost,
    coalesce(t.fouls_committed, 0) AS fouls_committed,
    coalesce(d.fouls_won, 0) AS fouls_won,
    coalesce(d.offsides, 0) AS offsides,
    coalesce(t.bad_touches, 0) AS bad_touches,
    coalesce(d.dispossessed, 0) AS dispossessed,
    coalesce(d.recoveries, 0) AS recoveries,
    coalesce(d.pressures, 0) AS pressures,
    coalesce(d.counterpressures, 0) AS counterpressures,
    coalesce(t.framed_passes, 0) AS framed_passes,
    coalesce(t.opponents_bypassed_by_passes, 0) AS opponents_bypassed_by_passes,
    coalesce(t.framed_carries, 0) AS framed_carries,
    coalesce(t.opponents_bypassed_by_carries, 0) AS opponents_bypassed_by_carries,
    coalesce(t.line_breaking_passes, 0) AS line_breaking_passes,
    coalesce(r.framed_receipts, 0) AS framed_receipts,
    coalesce(r.receipts_under_pressure, 0) AS receipts_under_pressure,
    coalesce(r.receipts_between_lines, 0) AS receipts_between_lines,
    coalesce(r.receipt_space, 0) AS receipt_space,  -- metres, summed over framed receipts
    coalesce(t.xt, 0) AS xt,
    coalesce(t.offensive_vaep, 0) AS offensive_vaep,
    coalesce(t.defensive_vaep, 0) AS defensive_vaep,
    coalesce(t.vaep, 0) AS vaep
FROM lineups AS l
LEFT JOIN totals AS t ON t.game_id = l.match_id AND t.player_id = l.player_id
LEFT JOIN conceded AS c ON c.game_id = l.match_id AND c.player_id = l.player_id
LEFT JOIN chains AS ch ON ch.game_id = l.match_id AND ch.player_id = l.player_id
LEFT JOIN cards AS k ON k.game_id = l.match_id AND k.player_id = l.player_id
LEFT JOIN duties AS d ON d.game_id = l.match_id AND d.player_id = l.player_id
LEFT JOIN receipts AS r ON r.game_id = l.match_id AND r.player_id = l.player_id
ORDER BY game_id, team_id, starter DESC, minutes DESC, player_id
