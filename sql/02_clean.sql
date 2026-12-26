-- Turn raw_results into one row per real benchmark run.
-- Nothing disappears silently: token_rows keeps every row, with a status saying why it stayed or went.

CREATE OR REPLACE TABLE gpu_specs   AS FROM read_csv('data/gpu_specs.csv',   header = true);
CREATE OR REPLACE TABLE model_specs AS FROM read_csv('data/model_specs.csv', header = true);
CREATE OR REPLACE TABLE gpu_aliases AS FROM read_csv('data/gpu_aliases.csv', header = true);
CREATE OR REPLACE TABLE label_fixes AS FROM read_csv('data/label_fixes.csv', header = true);

-- 1. Tokens/s rows only, with plain names and types.
CREATE OR REPLACE TEMP TABLE typed AS
SELECT
    version             AS round,
    ID                  AS result_id,
    Submitter           AS submitter,
    Category            AS division,
    Availability        AS availability,
    Platform            AS platform,
    Software            AS software,
    Accelerator         AS accelerator_raw,
    Nodes               AS nodes,
    TRY_CAST("a#" ->> '$' AS INTEGER) AS cards_per_node,
    "Total Accelerators" AS reported_total,
    Model               AS benchmark_raw,
    UsedModel           AS used_model,
    Scenario            AS scenario_raw,
    weight_data_types   AS dtype_raw,
    Performance_Result  AS tokens_per_s
FROM raw_results
WHERE Performance_Units = 'Tokens/s';

-- 2. Give every GPU, model, scenario and precision one standard name.
CREATE OR REPLACE TEMP TABLE named AS
SELECT
    t.*,
    a.gpu_id,
    a.hw_note,

    -- What really ran. Some open-division rows run a different model from the benchmark they are filed under.
    CASE
        WHEN used_model ILIKE '%pruned%' OR used_model ILIKE '%finetuned%' THEN 'llama3.1-405b-pruned'
        WHEN used_model ILIKE '%405b%'                                     THEN 'llama3.1-405b'
        WHEN used_model ILIKE 'llama2-70b%' OR used_model ILIKE 'llama-2-70b%' THEN 'llama2-70b'
        WHEN used_model ILIKE '%70b%'                                      THEN 'llama3-70b'
        WHEN used_model ILIKE '%8b' OR used_model ILIKE '%8b-edge'         THEN 'llama3.1-8b'
        WHEN used_model ILIKE 'gptj%'                                      THEN 'gpt-j-6b'
        WHEN used_model IN ('mixtral-8x7b', 'deepseek-r1', 'deepseek-v3', 'gpt-oss-120b') THEN used_model
    END AS model_id,

    -- Names without the accuracy tier (-99, -99.9) or the v5.0 "-interactive" tag.
    regexp_replace(used_model,    '-interactive|-99(\.9)?$', '', 'g') AS variant,
    regexp_replace(benchmark_raw, '-interactive|-99(\.9)?$', '', 'g') AS workload,

    -- v5.0 filed Interactive runs as a separate model under the Server scenario.
    CASE WHEN benchmark_raw LIKE '%interactive%' AND scenario_raw = 'Server'
         THEN 'Interactive' ELSE scenario_raw END AS scenario,

    CASE
        WHEN used_model ILIKE '%fp8%'               THEN 'fp8'  -- the model's own name beats the label
        WHEN f.result_id IS NOT NULL                THEN f.dtype_fixed  -- label shown to be wrong: label_fixes.csv
        WHEN lower(dtype_raw) IN ('dummy', 'unset') THEN NULL   -- never reported
        ELSE lower(dtype_raw)
    END AS dtype,

    -- GPUs = cards per node x nodes x GPUs per card, in every round.
    -- "(x87)" at the end of a name wins, because that cluster's last node was not full.
    COALESCE(TRY_CAST(regexp_extract(accelerator_raw, '\(x(\d+)\)$', 1) AS INTEGER),
             cards_per_node * nodes) * gpus_per_card AS n_gpus
FROM typed t
LEFT JOIN gpu_aliases a USING (accelerator_raw)
LEFT JOIN label_fixes f USING (result_id, dtype_raw);

-- 3. Mark what to drop. One system often files the same run several times: once per accuracy
--    tier, and (in v5.0) once more as "interactive Offline". Keep one copy, strictest tier first.
CREATE OR REPLACE TABLE token_rows AS
WITH grouped AS (
    SELECT *,
        COUNT(*)          OVER same_run AS copies,
        MAX(tokens_per_s) OVER same_run / MIN(tokens_per_s) OVER same_run - 1 AS copies_spread,
        ROW_NUMBER()      OVER (same_run ORDER BY benchmark_raw LIKE '%interactive%',
                                                  benchmark_raw LIKE '%99.9' DESC, result_id) AS copy_no
    FROM named
    WINDOW same_run AS (PARTITION BY round, submitter, platform, division, variant, scenario, dtype, software)
)
SELECT *,
    CASE
        WHEN accelerator_raw = '' THEN 'dropped: CPU only'
        WHEN gpu_id = 'MIXED'     THEN 'dropped: mixed GPU types'
        WHEN copy_no > 1          THEN 'dropped: near-duplicate'
        ELSE 'kept'
    END AS status
FROM grouped;

-- 4. The table every later stage uses.
CREATE OR REPLACE TABLE clean_results AS
WITH sized AS (
    SELECT *,
        CASE WHEN dtype IN ('fp4', 'mxfp4', 'uint4') THEN 4
             WHEN dtype IN ('fp8', 'int8')           THEN 8
             WHEN dtype IN ('fp16', 'bfloat16')      THEN 16
             WHEN dtype = 'fp32'                     THEN 32 END AS weight_bits,
        params_b * weight_bits / 8          AS weights_gb,   -- weights only, so a lower bound
        weights_gb / (memory_gb * n_gpus)   AS memory_used   -- share of all GPU memory in the system
    FROM token_rows
    JOIN gpu_specs   USING (gpu_id)
    JOIN model_specs USING (model_id)
    WHERE status = 'kept'
)
SELECT
    round, result_id, submitter, division, availability, platform, software,
    gpu_id, n_gpus, nodes, hw_note,
    model_id, variant, workload, scenario, dtype, weight_bits,
    tokens_per_s,
    tokens_per_s / n_gpus       AS tokens_per_s_per_gpu,
    log2(tokens_per_s / n_gpus) AS log2_speed,
    round(weights_gb, 1)        AS weights_gb,
    ceil(weights_gb / memory_gb)::INTEGER AS min_gpus_for_weights,
    round(memory_used, 3)       AS memory_used,
    CASE WHEN weights_gb IS NULL     THEN 'unknown'
         WHEN memory_used > 1        THEN 'does not fit'
         WHEN memory_used > 0.8      THEN 'barely fits'
         WHEN weights_gb > memory_gb THEN 'split across GPUs'
         ELSE 'fits on one GPU' END AS memory_fit,
    copies, round(copies_spread, 4) AS copies_spread
FROM sized
ORDER BY round, result_id, model_id, scenario;

-- 5. Eight v5.1 rows are labelled Queries/s, but all eight logs show the number is tokens/s.
--    The project rule is "Tokens/s rows only", so they stay out. This view keeps them in sight.
CREATE OR REPLACE VIEW mislabelled_rows AS
SELECT ID, Submitter, Accelerator, "a#", UsedModel, Scenario, Performance_Result, Performance_Units
FROM raw_results
WHERE version = 'v5.1' AND UsedModel = 'llama3.1-8b' AND Scenario = 'Interactive';
