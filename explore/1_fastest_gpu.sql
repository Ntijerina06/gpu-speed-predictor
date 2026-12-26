-- Q1. Which GPU is fastest per GPU for each model, running flat out (Offline)?
WITH per_gpu AS (
    SELECT model_id, gpu_id, median(tokens_per_s_per_gpu) AS speed, count(*) AS n_rows
    FROM clean_results WHERE scenario = 'Offline' GROUP BY ALL
)
SELECT model_id, gpu_id, round(speed, 1) AS tokens_per_s_per_gpu, n_rows,
       rank()   OVER (PARTITION BY model_id ORDER BY speed DESC) AS place,
       count(*) OVER (PARTITION BY model_id)                     AS gpus_tested
FROM per_gpu
QUALIFY place = 1 AND gpus_tested > 1
ORDER BY model_id;
