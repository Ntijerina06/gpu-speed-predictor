-- Q4. Which GPUs do the most work per watt on Llama 2 70B? Watts are rated maximums, not measured.
-- GPUs without a watts figure (GH200) are left out.
SELECT gpu_id, string_agg(DISTINCT dtype, ', ' ORDER BY dtype) AS precisions, count(*) AS n_rows, watts,
       round(median(tokens_per_s_per_gpu))         AS tokens_per_s_per_gpu,
       round(median(tokens_per_s_per_gpu / watts), 1) AS tokens_per_joule
FROM clean_results JOIN gpu_specs USING (gpu_id)
WHERE model_id = 'llama2-70b' AND scenario = 'Offline' AND division = 'closed' AND watts IS NOT NULL
GROUP BY ALL ORDER BY tokens_per_joule DESC;
