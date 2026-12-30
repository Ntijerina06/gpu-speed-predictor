CREATE OR REPLACE TEMP TABLE inputs AS
SELECT
    row_number() OVER (ORDER BY round, result_id, model_id, scenario) AS row_id,
    c.*,
    0.5 * log2(bandwidth_gbs / (active_params_b * weight_bits / 8))
  + 0.5 * log2(fp16_tflops * 1000 / (2 * active_params_b)) AS log2_formula
FROM clean_results c
JOIN gpu_specs   USING (gpu_id)
JOIN model_specs USING (model_id);

CREATE OR REPLACE TEMP TABLE by_model_scenario AS
SELECT gpu_id, model_id, scenario, median(log2_speed) AS v, median(log2_speed - log2_formula) AS gap FROM inputs GROUP BY ALL;
CREATE OR REPLACE TEMP TABLE by_model AS
SELECT gpu_id, model_id, median(log2_speed) AS v FROM inputs GROUP BY ALL;
CREATE OR REPLACE TEMP TABLE by_scenario AS
SELECT gpu_id, scenario, median(log2_speed) AS v, median(log2_speed - log2_formula) AS gap FROM inputs GROUP BY ALL;

CREATE OR REPLACE TABLE baselines AS
WITH predicted AS (
    SELECT r.*,
        COALESCE(
            (SELECT median(v) FROM by_model_scenario o
              WHERE o.gpu_id <> r.gpu_id AND o.model_id = r.model_id AND o.scenario = r.scenario),
            (SELECT median(v) FROM by_model o WHERE o.gpu_id <> r.gpu_id AND o.model_id = r.model_id),
            (SELECT median(v) FROM by_scenario o WHERE o.gpu_id <> r.gpu_id AND o.scenario = r.scenario)
        ) AS typical_log2,
        r.log2_formula + (SELECT median(gap) FROM by_scenario o
                           WHERE o.gpu_id <> r.gpu_id AND o.scenario = r.scenario) AS formula_log2,
        r.log2_formula + (SELECT median(gap) FROM by_model_scenario o
                           WHERE o.gpu_id <> r.gpu_id AND o.model_id = r.model_id
                             AND o.scenario = r.scenario) AS scaled_log2
    FROM inputs r
)
SELECT row_id, round, result_id, gpu_id, model_id, scenario, n_gpus, log2_speed, typical_log2, formula_log2, scaled_log2,
    100 * abs(2 ** (typical_log2 - log2_speed) - 1) AS typical_error_pct,
    100 * abs(2 ** (formula_log2 - log2_speed) - 1) AS formula_error_pct,
    100 * abs(2 ** (scaled_log2  - log2_speed) - 1) AS scaled_error_pct
FROM predicted;
