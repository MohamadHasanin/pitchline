-- One row per player over all their matches, for scouting: raw totals, and raw and
-- possession-adjusted (padj) figures per 90 minutes, for players with at least
-- settings.min_minutes. The penalty shootout (period 5) isn't counted. Leave out
-- position_group = 'Goalkeeper' when comparing outfield players, and keep only them for the
-- goalkeeping figures (saves, claims, punches, pick-ups, goals conceded, save_pct), which
-- aren't possession-adjusted: they depend on the shots faced.
-- Possession adjustment, per match before summing, as if the match had been 50/50:
--   attacking counts (not VAEP, which already reflects the situation) x 0.5 / own share
--   defensive counts x 0.5 / the opponent's share
WITH settings AS (SELECT 180 AS min_minutes),  -- two full matches; less is too noisy per 90
acts AS (  -- as in player_match.sql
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
        count(*) FILTER (type_name = 'clearance') AS clearances,
        count(*) FILTER (type_name = 'keeper_save') AS saves,
        count(*) FILTER (type_name = 'keeper_claim') AS claims,
        count(*) FILTER (type_name = 'keeper_punch') AS punches,
        count(*) FILTER (type_name = 'keeper_pick_up') AS pick_ups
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
        c.goals_conceded
    FROM lineups AS l
    JOIN shares AS s ON s.game_id = l.match_id AND s.team_id = l.team_id
    LEFT JOIN totals AS t ON t.game_id = l.match_id AND t.player_id = l.player_id
    LEFT JOIN conceded AS c ON c.game_id = l.match_id AND c.player_id = l.player_id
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
        coalesce(sum(shots), 0)::BIGINT AS shots,
        coalesce(sum(passes), 0)::BIGINT AS passes,
        coalesce(sum(passes_completed), 0)::BIGINT AS passes_completed,
        coalesce(sum(progressive_passes), 0)::BIGINT AS progressive_passes,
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
        coalesce(sum(goals * attack_factor), 0) AS goals_padj,
        coalesce(sum(xg * attack_factor), 0) AS xg_padj,
        coalesce(sum(shots * attack_factor), 0) AS shots_padj,
        coalesce(sum(passes_completed * attack_factor), 0) AS passes_completed_padj,
        coalesce(sum(progressive_passes * attack_factor), 0) AS progressive_passes_padj,
        coalesce(sum(xt * attack_factor), 0) AS xt_padj,
        coalesce(sum(tackles * defence_factor), 0) AS tackles_padj,
        coalesce(sum(interceptions * defence_factor), 0) AS interceptions_padj,
        coalesce(sum(clearances * defence_factor), 0) AS clearances_padj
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
    p.shots,
    p.passes,
    p.passes_completed,
    p.passes_completed / nullif(p.passes, 0) AS pass_completion,  -- over all matches
    p.progressive_passes,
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
    -- share of shots on target faced that were saved; goalkeepers only
    CASE WHEN pos.position_group = 'Goalkeeper'
        THEN p.saves / nullif(p.saves + p.goals_conceded, 0) END AS save_pct,
    -- per 90 minutes
    p.goals / p.minutes * 90 AS goals_p90,
    p.xg / p.minutes * 90 AS xg_p90,
    p.shots / p.minutes * 90 AS shots_p90,
    p.passes_completed / p.minutes * 90 AS passes_completed_p90,
    p.progressive_passes / p.minutes * 90 AS progressive_passes_p90,
    p.xt / p.minutes * 90 AS xt_p90,
    p.offensive_vaep / p.minutes * 90 AS offensive_vaep_p90,
    p.defensive_vaep / p.minutes * 90 AS defensive_vaep_p90,
    p.vaep / p.minutes * 90 AS vaep_p90,
    p.tackles / p.minutes * 90 AS tackles_p90,
    p.interceptions / p.minutes * 90 AS interceptions_p90,
    p.clearances / p.minutes * 90 AS clearances_p90,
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
    p.clearances_padj / p.minutes * 90 AS clearances_padj_p90
FROM players AS p
JOIN positions AS pos ON pos.player_id = p.player_id
ORDER BY p.team_name, p.minutes DESC
