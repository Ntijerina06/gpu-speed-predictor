-- Q5. Same GPU, model, scenario, precision and round, different vendor: how much do results differ?
-- This is the noise floor. No model can reliably predict better than this.
WITH setups AS (
    SELECT *, median(tokens_per_s_per_gpu) OVER setup AS typical

    FROM clean_results WHERE division = 'closed'
    WINDOW setup AS (PARTITION BY gpu_id, model_id, scenario, dtype, round)
), enough AS (
    SELECT gpu_id, model_id, scenario, dtype, round FROM setups
    GROUP BY ALL HAVING count(DISTINCT submitter) >= 3
)
SELECT scenario, count(*) AS n_rows,
       round(100 * median(abs(tokens_per_s_per_gpu / typical - 1)), 1)             AS median_diff_pct,
       round(100 * quantile_cont(abs(tokens_per_s_per_gpu / typical - 1), 0.9), 1) AS p90_diff_pct
FROM setups SEMI JOIN enough USING (gpu_id, model_id, scenario, dtype, round)
GROUP BY ALL ORDER BY scenario;
