-- Q3. Did the same GPU get faster from one MLPerf round to the next? The chip didn't change, so most of a gain should be software.
WITH per_round AS (
    SELECT gpu_id, model_id, scenario, dtype, round,
           median(tokens_per_s_per_gpu) AS speed, count(*) AS n_rows
    FROM clean_results WHERE division = 'closed' GROUP BY ALL
), change AS (
    SELECT *, lag(speed)  OVER same_setup AS old_speed,
              lag(n_rows) OVER same_setup AS old_rows
    FROM per_round
    WINDOW same_setup AS (PARTITION BY gpu_id, model_id, scenario, dtype ORDER BY round)
)
SELECT model_id, count(*) AS comparisons,
       round(median(speed / old_speed), 2) AS typical_gain,
       round(max(speed / old_speed), 2)    AS biggest_gain
FROM change WHERE n_rows >= 2 AND old_rows >= 2
GROUP BY ALL ORDER BY typical_gain DESC;
