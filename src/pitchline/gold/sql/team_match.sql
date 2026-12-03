-- One row per team per match, for match reports. The penalty shootout (period 5) isn't
-- counted, so a match decided on penalties is a draw (D). Goals include the opponent's own
-- goals; possession share is each team's share of the time both teams had the ball.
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
    us.shots,
    coalesce(k.yellow_cards, 0) AS yellow_cards,
    coalesce(k.red_cards, 0) AS red_cards,
    p.possessions,
    p.possession_seconds / (p.possession_seconds + q.possession_seconds) AS possession_share,
    p.possessions_ending_in_shot,
    us.passes,
    us.passes_completed / nullif(us.passes, 0) AS pass_completion,
    us.xt,
    us.vaep
FROM sides AS s
JOIN teams AS t ON t.match_id = s.game_id AND t.team_id = s.team_id
JOIN teams AS o ON o.match_id = s.game_id AND o.team_id = s.opponent_id
JOIN totals AS us ON us.game_id = s.game_id AND us.team_id = s.team_id
JOIN totals AS them ON them.game_id = s.game_id AND them.team_id = s.opponent_id
JOIN spells AS p ON p.game_id = s.game_id AND p.team_id = s.team_id
JOIN spells AS q ON q.game_id = s.game_id AND q.team_id = s.opponent_id
LEFT JOIN cards AS k ON k.game_id = s.game_id AND k.team_id = s.team_id
ORDER BY s.match_date, s.game_id, s.is_home DESC
