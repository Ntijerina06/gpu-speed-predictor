-- Q2. How much speed is lost to a response-time limit? Compares runs on the same system and software.
SELECT model_id, s.scenario, count(*) AS pairs,
       round(100 * median(s.tokens_per_s / o.tokens_per_s)) AS pct_of_offline_speed
FROM clean_results o
JOIN clean_results s USING (round, submitter, platform, division, variant, dtype, software, model_id)
WHERE o.scenario = 'Offline' AND s.scenario <> 'Offline'
GROUP BY ALL HAVING pairs >= 10
ORDER BY s.scenario, pct_of_offline_speed;
