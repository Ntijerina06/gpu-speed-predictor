-- Each check counts bad rows, so 0 means pass. build.py stops if any check fails.
CREATE OR REPLACE TABLE checks AS

SELECT 'no Tokens/s row went missing' AS check_name,
       abs((SELECT count(*) FROM raw_results WHERE Performance_Units = 'Tokens/s')
         - (SELECT count(*) FROM token_rows)) AS bad_rows
UNION ALL
SELECT 'every kept row reached clean_results',
       abs((SELECT count(*) FROM token_rows WHERE status = 'kept') - (SELECT count(*) FROM clean_results))
UNION ALL
SELECT 'every GPU name is recognised', count(*) FROM token_rows WHERE accelerator_raw <> '' AND gpu_id IS NULL
UNION ALL
SELECT 'every model name is recognised', count(*) FROM token_rows WHERE model_id IS NULL
UNION ALL
SELECT 'every speed is a positive number', count(*) FROM clean_results WHERE (tokens_per_s_per_gpu > 0) IS NOT TRUE
UNION ALL
SELECT 'no duplicate runs are left', count(*) FROM (
    SELECT 1 FROM clean_results
    GROUP BY round, submitter, platform, division, variant, scenario, dtype, software HAVING count(*) > 1)
UNION ALL
SELECT 'GPU counts match v6.0''s own total, or hw_note says why', count(*)
FROM token_rows WHERE status = 'kept' AND n_gpus <> reported_total AND hw_note IS NULL
UNION ALL
SELECT 'no model is bigger than the system holding it', count(*) FROM clean_results WHERE memory_fit = 'does not fit'
UNION ALL
SELECT 'every filled-in GPU spec has a source URL', count(*) FROM gpu_specs
WHERE (memory_gb     IS NOT NULL AND memory_url    IS NULL)
   OR (bandwidth_gbs IS NOT NULL AND bandwidth_url IS NULL)
   OR (fp16_tflops   IS NOT NULL AND fp16_url      IS NULL)
   OR (watts         IS NOT NULL AND watts_url     IS NULL)
UNION ALL
-- If a dual card really holds two B60s, its per-GPU speed should match a single B60.
SELECT 'dual B60 matches single B60 within 10%', count(*) FROM (
    SELECT median(tokens_per_s_per_gpu) FILTER (hw_note IS NOT NULL)
         / median(tokens_per_s_per_gpu) FILTER (hw_note IS NULL) AS ratio
    FROM clean_results WHERE gpu_id = 'Arc Pro B60' AND round = 'v6.0'
    GROUP BY model_id, scenario)
WHERE ratio NOT BETWEEN 0.9 AND 1.1;
