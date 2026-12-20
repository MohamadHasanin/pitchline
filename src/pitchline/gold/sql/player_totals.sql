-- One row per player over all their matches, for scouting: raw totals, and raw and
-- possession-adjusted (padj) figures per 90 minutes, for players with at least
-- settings.min_minutes. The penalty shootout (period 5) isn't counted. Leave out
-- position_group = 'Goalkeeper' when comparing outfield players, and keep only them for the
-- goalkeeping figures (saves, claims, punches, pick-ups, goals conceded, save_pct), which
-- aren't possession-adjusted: they depend on the shots faced.
-- Possession adjustment, per match before summing, as if the match had been 50/50:
--   attacking counts (not VAEP, which already reflects the situation) x 0.5 / own share
--   defensive counts x 0.5 / the opponent's share
-- The 360 figures (see player_match.sql) are rates per framed pass, carry or receipt, not
-- per 90: how many events have a usable freeze frame varies by match. They're missing below
-- settings.min_framed events.
WITH settings AS (
    SELECT
        180 AS min_minutes,  -- two full matches; less is too noisy per 90
        50 AS min_framed  -- framed passes or receipts: a share's error is then about +-6 points
),
acts AS (  -- as in player_match.sql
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
totals AS (  -- per player per match, as in player_match.sql
    SELECT
        game_id,
        player_id,
        count(*) FILTER (is_shot AND result_name = 'success') AS goals,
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
        count(*) FILTER (is_shot) AS shots,
        count(*) FILTER (is_pass) AS passes,
        count(*) FILTER (is_pass AND result_name = 'success') AS passes_completed,
        count(*) FILTER (is_pass AND result_name = 'success' AND is_progressive)
            AS progressive_passes,
        count(*) FILTER (is_back_pass) AS backward_passes,
        count(*) FILTER (is_back_pass AND result_name = 'success') AS backward_passes_completed,
        -- what the team did right after his completed back passes
        coalesce(sum(xt_following) FILTER (is_back_pass AND result_name = 'success'), 0)
            AS backward_xt_following,
        sum(xt) AS xt,
        sum(offensive_value) AS offensive_vaep,
        sum(defensive_value) AS defensive_vaep,
        sum(vaep_value) AS vaep,
        count(*) FILTER (type_name = 'tackle') AS tackles,
        count(*) FILTER (type_name = 'interception') AS interceptions,
        count(*) FILTER (type_name = 'clearance') AS clearances,
        count(*) FILTER (type_name = 'foul') AS fouls_committed,
        -- miscontrols; SPADL also files own goals as bad touches, which aren't counted here
        count(*) FILTER (type_name = 'bad_touch' AND result_name <> 'owngoal') AS bad_touches,
        count(*) FILTER (type_name = 'keeper_save') AS saves,
        count(*) FILTER (type_name = 'keeper_claim') AS claims,
        count(*) FILTER (type_name = 'keeper_punch') AS punches,
        count(*) FILTER (type_name = 'keeper_pick_up') AS pick_ups,
        -- 360, as in player_match.sql
        count(*) FILTER (is_pass AND opponents_bypassed IS NOT NULL) AS framed_passes,
        coalesce(sum(opponents_bypassed) FILTER (is_pass AND result_name = 'success'), 0)
            AS opponents_bypassed_by_passes,  -- by his completed passes
        -- carries (SPADL dribbles) with a usable freeze frame, and those they bypassed
        count(*) FILTER (type_name = 'dribble' AND opponents_bypassed IS NOT NULL)
            AS framed_carries,
        coalesce(
            sum(opponents_bypassed) FILTER (type_name = 'dribble' AND result_name = 'success'), 0
        ) AS opponents_bypassed_by_carries,
        count(*) FILTER (
            type_name IN ('pass', 'cross') AND result_name = 'success' AND opponents_bypassed >= 3
        ) AS line_breaking_passes
    FROM acts
    GROUP BY game_id, player_id
),
conceded AS (  -- goals from the opponent's shots while on the pitch, as in player_match.sql
    SELECT l.match_id AS game_id, l.player_id, count(*) AS goals_conceded
    FROM lineups AS l
    JOIN acts AS g
        ON g.game_id = l.match_id
        AND g.team_id <> l.team_id
        AND g.is_shot
        AND g.result_name = 'success'  -- own goals aren't counted: no save was possible
        AND (g.period_id > l.start_period
            OR (g.period_id = l.start_period AND g.time_seconds >= l.start_seconds))
        AND (g.period_id < l.end_period
            OR (g.period_id = l.end_period AND g.time_seconds <= l.end_seconds))
    GROUP BY l.match_id, l.player_id
),
possession_xg AS (  -- xG chain and buildup, as in player_match.sql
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
cards AS (  -- the cards each player was shown, as in player_match.sql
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
duties AS (  -- as in player_match.sql, from events_extra: duels in the air, losing the ball, winning it back, pressing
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
receipts AS (  -- 360: the ball receipts with a usable freeze frame, as in player_match.sql
    SELECT
        e.match_id AS game_id,
        e.player_id,
        count(*) AS framed_receipts,
        count(*) FILTER (c.nearest_opponent <= 3) AS receipts_under_pressure,
        count(*) FILTER (
            e.x < c.defensive_line_x AND c.opponents_goal_side <= 5 AND c.opponents_behind >= 2
        ) AS receipts_between_lines,
        coalesce(sum(c.nearest_opponent), 0) AS receipt_space
    FROM events AS e
    JOIN event_context AS c ON c.game_id = e.match_id AND c.event_id = e.event_id
    WHERE json_extract_string(e.extra, '$.type') = 'Ball Receipt*' AND e.period < 5
    GROUP BY e.match_id, e.player_id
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
        l.team_name,
        l.player_id,
        coalesce(l.player_nickname, l.player_name) AS player_name,
        l.position_group,
        l.minutes,
        s.own_share,
        0.5 / s.own_share AS attack_factor,
        0.5 / (1 - s.own_share) AS defence_factor,
        t.* EXCLUDE (game_id, player_id),
        c.goals_conceded,
        ch.xg_chain,
        ch.xg_buildup,
        k.yellow_cards,
        k.red_cards,
        d.* EXCLUDE (game_id, player_id),
        r.* EXCLUDE (game_id, player_id)
    FROM lineups AS l
    JOIN shares AS s ON s.game_id = l.match_id AND s.team_id = l.team_id
    LEFT JOIN totals AS t ON t.game_id = l.match_id AND t.player_id = l.player_id
    LEFT JOIN conceded AS c ON c.game_id = l.match_id AND c.player_id = l.player_id
    LEFT JOIN chains AS ch ON ch.game_id = l.match_id AND ch.player_id = l.player_id
    LEFT JOIN cards AS k ON k.game_id = l.match_id AND k.player_id = l.player_id
    LEFT JOIN duties AS d ON d.game_id = l.match_id AND d.player_id = l.player_id
    LEFT JOIN receipts AS r ON r.game_id = l.match_id AND r.player_id = l.player_id
),
positions AS (  -- the position group a player spent most minutes in
    SELECT player_id, arg_max(position_group, group_minutes) AS position_group
    FROM (
        SELECT player_id, position_group, sum(minutes) AS group_minutes
        FROM per_match
        GROUP BY player_id, position_group
    )
    GROUP BY player_id
),
players AS (  -- totals over all matches (counts cast back: DuckDB sums them as
    -- 128-bit integers, which Parquet would store as decimals); adjusted ones match by match
    SELECT
        player_id,
        any_value(player_name) AS player_name,
        any_value(team_id) AS team_id,
        any_value(team_name) AS team_name,
        count(*) AS matches,
        sum(minutes) AS minutes,
        coalesce(sum(goals), 0)::BIGINT AS goals,
        coalesce(sum(xg), 0) AS xg,
        coalesce(sum(assists), 0)::BIGINT AS assists,
        coalesce(sum(key_passes), 0)::BIGINT AS key_passes,
        coalesce(sum(xa), 0) AS xa,
        coalesce(sum(xg_chain), 0) AS xg_chain,
        coalesce(sum(xg_buildup), 0) AS xg_buildup,
        coalesce(sum(shots), 0)::BIGINT AS shots,
        coalesce(sum(passes), 0)::BIGINT AS passes,
        coalesce(sum(passes_completed), 0)::BIGINT AS passes_completed,
        coalesce(sum(progressive_passes), 0)::BIGINT AS progressive_passes,
        coalesce(sum(backward_passes), 0)::BIGINT AS backward_passes,
        coalesce(sum(backward_passes_completed), 0)::BIGINT AS backward_passes_completed,
        coalesce(sum(backward_xt_following), 0) AS backward_xt_following,
        coalesce(sum(xt), 0) AS xt,
        coalesce(sum(offensive_vaep), 0) AS offensive_vaep,
        coalesce(sum(defensive_vaep), 0) AS defensive_vaep,
        coalesce(sum(vaep), 0) AS vaep,
        coalesce(sum(tackles), 0)::BIGINT AS tackles,
        coalesce(sum(interceptions), 0)::BIGINT AS interceptions,
        coalesce(sum(clearances), 0)::BIGINT AS clearances,
        coalesce(sum(saves), 0)::BIGINT AS saves,
        coalesce(sum(claims), 0)::BIGINT AS claims,
        coalesce(sum(punches), 0)::BIGINT AS punches,
        coalesce(sum(pick_ups), 0)::BIGINT AS pick_ups,
        coalesce(sum(goals_conceded), 0)::BIGINT AS goals_conceded,
        coalesce(sum(yellow_cards), 0)::BIGINT AS yellow_cards,
        coalesce(sum(red_cards), 0)::BIGINT AS red_cards,
        coalesce(sum(npg), 0)::BIGINT AS npg,
        coalesce(sum(penalties), 0)::BIGINT AS penalties,
        coalesce(sum(penalties_scored), 0)::BIGINT AS penalties_scored,
        coalesce(sum(take_ons), 0)::BIGINT AS take_ons,
        coalesce(sum(take_ons_completed), 0)::BIGINT AS take_ons_completed,
        coalesce(sum(progressive_carries), 0)::BIGINT AS progressive_carries,
        coalesce(sum(passes_into_final_third), 0)::BIGINT AS passes_into_final_third,
        coalesce(sum(passes_into_box), 0)::BIGINT AS passes_into_box,
        coalesce(sum(crosses_completed), 0)::BIGINT AS crosses_completed,
        coalesce(sum(long_balls), 0)::BIGINT AS long_balls,
        coalesce(sum(long_balls_completed), 0)::BIGINT AS long_balls_completed,
        coalesce(sum(touches_in_box), 0)::BIGINT AS touches_in_box,
        coalesce(sum(fouls_committed), 0)::BIGINT AS fouls_committed,
        coalesce(sum(fouls_won), 0)::BIGINT AS fouls_won,
        coalesce(sum(offsides), 0)::BIGINT AS offsides,
        coalesce(sum(bad_touches), 0)::BIGINT AS bad_touches,
        coalesce(sum(dispossessed), 0)::BIGINT AS dispossessed,
        coalesce(sum(aerials_won), 0)::BIGINT AS aerials_won,
        coalesce(sum(aerials_lost), 0)::BIGINT AS aerials_lost,
        coalesce(sum(recoveries), 0)::BIGINT AS recoveries,
        coalesce(sum(pressures), 0)::BIGINT AS pressures,
        coalesce(sum(counterpressures), 0)::BIGINT AS counterpressures,
        coalesce(sum(npxg), 0) AS npxg,
        coalesce(sum(carry_distance), 0) AS carry_distance,
        coalesce(sum(framed_passes), 0)::BIGINT AS framed_passes,
        coalesce(sum(opponents_bypassed_by_passes), 0)::BIGINT AS opponents_bypassed_by_passes,
        coalesce(sum(framed_carries), 0)::BIGINT AS framed_carries,
        coalesce(sum(opponents_bypassed_by_carries), 0)::BIGINT AS opponents_bypassed_by_carries,
        coalesce(sum(line_breaking_passes), 0)::BIGINT AS line_breaking_passes,
        coalesce(sum(framed_receipts), 0)::BIGINT AS framed_receipts,
        coalesce(sum(receipts_under_pressure), 0)::BIGINT AS receipts_under_pressure,
        coalesce(sum(receipts_between_lines), 0)::BIGINT AS receipts_between_lines,
        coalesce(sum(receipt_space), 0) AS receipt_space,
        coalesce(sum(goals * attack_factor), 0) AS goals_padj,
        coalesce(sum(xg * attack_factor), 0) AS xg_padj,
        coalesce(sum(shots * attack_factor), 0) AS shots_padj,
        coalesce(sum(passes_completed * attack_factor), 0) AS passes_completed_padj,
        coalesce(sum(progressive_passes * attack_factor), 0) AS progressive_passes_padj,
        coalesce(sum(xt * attack_factor), 0) AS xt_padj,
        coalesce(sum(tackles * defence_factor), 0) AS tackles_padj,
        coalesce(sum(interceptions * defence_factor), 0) AS interceptions_padj,
        coalesce(sum(clearances * defence_factor), 0) AS clearances_padj,
        coalesce(sum(npxg * attack_factor), 0) AS npxg_padj,
        coalesce(sum(take_ons_completed * attack_factor), 0) AS take_ons_completed_padj,
        coalesce(sum(progressive_carries * attack_factor), 0) AS progressive_carries_padj,
        coalesce(sum(passes_into_final_third * attack_factor), 0) AS passes_into_final_third_padj,
        coalesce(sum(passes_into_box * attack_factor), 0) AS passes_into_box_padj,
        coalesce(sum(touches_in_box * attack_factor), 0) AS touches_in_box_padj,
        coalesce(sum(pressures * defence_factor), 0) AS pressures_padj,
        coalesce(sum(recoveries * defence_factor), 0) AS recoveries_padj,
        coalesce(sum(aerials_won * defence_factor), 0) AS aerials_won_padj
    FROM per_match
    GROUP BY player_id
    HAVING sum(minutes) >= (SELECT min_minutes FROM settings)
)
SELECT
    p.player_id,
    p.player_name,
    p.team_id,
    p.team_name,
    pos.position_group,
    p.matches,
    p.minutes,
    -- raw totals
    p.goals,
    p.xg,
    p.assists,
    p.key_passes,
    p.xa,  -- expected assists
    p.xg_chain,  -- xG of the team's possessions he took part in
    p.xg_buildup,  -- same, without those where he only finished or set up the shot
    p.shots,
    p.passes,
    p.passes_completed,
    p.passes_completed / nullif(p.passes, 0) AS pass_completion,  -- over all matches
    p.progressive_passes,
    p.backward_passes,  -- open play only
    p.backward_passes_completed,
    p.backward_passes_completed / nullif(p.backward_passes, 0) AS backward_pass_completion,
    p.backward_xt_following,
    -- average follow-up per completed back pass: the fairer comparison between players
    p.backward_xt_following / nullif(p.backward_passes_completed, 0)
        AS backward_xt_following_per_pass,
    p.xt,
    p.offensive_vaep,
    p.defensive_vaep,
    p.vaep,
    p.tackles,
    p.interceptions,
    p.clearances,
    p.saves,
    p.claims,
    p.punches,
    p.pick_ups,
    p.goals_conceded,  -- from shots, while on the pitch
    p.yellow_cards,  -- second yellows included
    p.red_cards,  -- straight reds and second yellows
    p.npg,
    p.npxg,
    p.penalties,
    p.penalties_scored,
    p.take_ons,
    p.take_ons_completed,
    p.progressive_carries,
    p.carry_distance,
    p.passes_into_final_third,
    p.passes_into_box,
    p.crosses_completed,
    p.long_balls,
    p.long_balls_completed,
    p.touches_in_box,
    p.fouls_committed,
    p.fouls_won,
    p.offsides,
    p.bad_touches,
    p.dispossessed,
    p.aerials_won,
    p.aerials_lost,
    p.recoveries,
    p.pressures,
    p.counterpressures,
    -- success rates over all matches
    p.take_ons_completed / nullif(p.take_ons, 0) AS take_on_success,
    p.long_balls_completed / nullif(p.long_balls, 0) AS long_ball_completion,
    p.aerials_won / nullif(p.aerials_won + p.aerials_lost, 0) AS aerial_win_rate,
    -- share of shots on target faced that were saved; goalkeepers only
    CASE WHEN pos.position_group = 'Goalkeeper'
        THEN p.saves / nullif(p.saves + p.goals_conceded, 0) END AS save_pct,
    -- 360: totals, and rates per framed event (missing below settings.min_framed)
    p.framed_passes,
    p.opponents_bypassed_by_passes,  -- by his completed passes
    p.framed_carries,
    p.opponents_bypassed_by_carries,
    p.line_breaking_passes,  -- completed, open play, 3 or more opponents bypassed
    p.framed_receipts,
    p.receipts_under_pressure,  -- nearest opponent within 3 m
    p.receipts_between_lines,
    CASE WHEN p.framed_passes >= s.min_framed
        THEN p.opponents_bypassed_by_passes / p.framed_passes END AS opponents_bypassed_per_pass,
    CASE WHEN p.framed_carries >= s.min_framed
        THEN p.opponents_bypassed_by_carries / p.framed_carries END
        AS opponents_bypassed_per_carry,
    CASE WHEN p.framed_passes >= s.min_framed
        THEN p.line_breaking_passes / p.framed_passes END AS line_breaking_share,
    CASE WHEN p.framed_receipts >= s.min_framed
        THEN p.receipts_under_pressure / p.framed_receipts END AS under_pressure_share,
    CASE WHEN p.framed_receipts >= s.min_framed
        THEN p.receipts_between_lines / p.framed_receipts END AS between_lines_share,
    -- mean metres to the nearest opponent when he receives
    CASE WHEN p.framed_receipts >= s.min_framed
        THEN p.receipt_space / p.framed_receipts END AS space_on_receipt,
    -- per 90 minutes
    p.goals / p.minutes * 90 AS goals_p90,
    p.xg / p.minutes * 90 AS xg_p90,
    p.assists / p.minutes * 90 AS assists_p90,
    p.key_passes / p.minutes * 90 AS key_passes_p90,
    p.xa / p.minutes * 90 AS xa_p90,
    p.xg_chain / p.minutes * 90 AS xg_chain_p90,
    p.xg_buildup / p.minutes * 90 AS xg_buildup_p90,
    p.shots / p.minutes * 90 AS shots_p90,
    p.passes_completed / p.minutes * 90 AS passes_completed_p90,
    p.progressive_passes / p.minutes * 90 AS progressive_passes_p90,
    p.backward_passes / p.minutes * 90 AS backward_passes_p90,
    p.backward_xt_following / p.minutes * 90 AS backward_xt_following_p90,
    p.xt / p.minutes * 90 AS xt_p90,
    p.offensive_vaep / p.minutes * 90 AS offensive_vaep_p90,
    p.defensive_vaep / p.minutes * 90 AS defensive_vaep_p90,
    p.vaep / p.minutes * 90 AS vaep_p90,
    p.tackles / p.minutes * 90 AS tackles_p90,
    p.interceptions / p.minutes * 90 AS interceptions_p90,
    p.clearances / p.minutes * 90 AS clearances_p90,
    p.npg / p.minutes * 90 AS npg_p90,
    p.npxg / p.minutes * 90 AS npxg_p90,
    p.take_ons / p.minutes * 90 AS take_ons_p90,
    p.take_ons_completed / p.minutes * 90 AS take_ons_completed_p90,
    p.progressive_carries / p.minutes * 90 AS progressive_carries_p90,
    p.carry_distance / p.minutes * 90 AS carry_distance_p90,
    p.passes_into_final_third / p.minutes * 90 AS passes_into_final_third_p90,
    p.passes_into_box / p.minutes * 90 AS passes_into_box_p90,
    p.crosses_completed / p.minutes * 90 AS crosses_completed_p90,
    p.long_balls / p.minutes * 90 AS long_balls_p90,
    p.long_balls_completed / p.minutes * 90 AS long_balls_completed_p90,
    p.touches_in_box / p.minutes * 90 AS touches_in_box_p90,
    p.fouls_committed / p.minutes * 90 AS fouls_committed_p90,
    p.fouls_won / p.minutes * 90 AS fouls_won_p90,
    p.offsides / p.minutes * 90 AS offsides_p90,
    p.bad_touches / p.minutes * 90 AS bad_touches_p90,
    p.dispossessed / p.minutes * 90 AS dispossessed_p90,
    p.aerials_won / p.minutes * 90 AS aerials_won_p90,
    p.aerials_lost / p.minutes * 90 AS aerials_lost_p90,
    p.recoveries / p.minutes * 90 AS recoveries_p90,
    p.pressures / p.minutes * 90 AS pressures_p90,
    p.counterpressures / p.minutes * 90 AS counterpressures_p90,
    p.saves / p.minutes * 90 AS saves_p90,
    p.claims / p.minutes * 90 AS claims_p90,
    p.punches / p.minutes * 90 AS punches_p90,
    p.pick_ups / p.minutes * 90 AS pick_ups_p90,
    p.goals_conceded / p.minutes * 90 AS goals_conceded_p90,
    -- possession-adjusted, per 90 minutes (VAEP isn't adjusted)
    p.goals_padj / p.minutes * 90 AS goals_padj_p90,
    p.xg_padj / p.minutes * 90 AS xg_padj_p90,
    p.shots_padj / p.minutes * 90 AS shots_padj_p90,
    p.passes_completed_padj / p.minutes * 90 AS passes_completed_padj_p90,
    p.progressive_passes_padj / p.minutes * 90 AS progressive_passes_padj_p90,
    p.xt_padj / p.minutes * 90 AS xt_padj_p90,
    p.tackles_padj / p.minutes * 90 AS tackles_padj_p90,
    p.interceptions_padj / p.minutes * 90 AS interceptions_padj_p90,
    p.clearances_padj / p.minutes * 90 AS clearances_padj_p90,
    p.npxg_padj / p.minutes * 90 AS npxg_padj_p90,
    p.take_ons_completed_padj / p.minutes * 90 AS take_ons_completed_padj_p90,
    p.progressive_carries_padj / p.minutes * 90 AS progressive_carries_padj_p90,
    p.passes_into_final_third_padj / p.minutes * 90 AS passes_into_final_third_padj_p90,
    p.passes_into_box_padj / p.minutes * 90 AS passes_into_box_padj_p90,
    p.touches_in_box_padj / p.minutes * 90 AS touches_in_box_padj_p90,
    p.pressures_padj / p.minutes * 90 AS pressures_padj_p90,
    p.recoveries_padj / p.minutes * 90 AS recoveries_padj_p90,
    p.aerials_won_padj / p.minutes * 90 AS aerials_won_padj_p90
FROM players AS p
JOIN positions AS pos ON pos.player_id = p.player_id
CROSS JOIN settings AS s
-- a set order on every run: minutes are summed in parallel, so equal totals (full matches)
-- can differ in the 13th decimal; rounded, they tie, and player_id decides
ORDER BY p.team_name, round(p.minutes, 6) DESC, p.player_id
