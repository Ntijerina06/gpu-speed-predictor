"""Stage 6b: score the locked predictions against the real T4.   python compare_t4.py"""
import duckdb
import matplotlib.pyplot as plt

rows = duckdb.sql("""
    WITH measured AS (
        SELECT model, concurrency, median(output_tokens_per_s) AS actual,
               100 * (max(output_tokens_per_s) - min(output_tokens_per_s)) / median(output_tokens_per_s) AS spread_pct
        FROM 'data/t4_measured.csv' GROUP BY ALL)
    SELECT model, concurrency, round(actual, 1) AS actual, predicted_tokens_per_s AS predicted,
           round(100 * (predicted_tokens_per_s / actual - 1), 1) AS error_pct, round(spread_pct, 1) AS spread_pct,
           actual BETWEEN low_80 AND high_80 AS in_80, actual BETWEEN low_90 AND high_90 AS in_90, low_80, high_80
    FROM measured
    JOIN (SELECT *, split_part(setup, '/', 2) AS model FROM 'data/t4_predictions.csv') USING (model, concurrency)
    ORDER BY concurrency DESC, actual DESC""")
print(rows)
print(duckdb.sql("""SELECT coalesce(concurrency::VARCHAR, 'all') AS concurrency, count(*) AS setups,
                    round(median(abs(error_pct)), 1) AS median_error_pct, sum(in_80::INT) AS in_80, sum(in_90::INT) AS in_90
                    FROM rows GROUP BY ROLLUP (concurrency)"""))

data = rows.fetchall()
fig, ax = plt.subplots(figsize=(8, 4.8))
for i, r in enumerate(data):
    ax.plot([r[8], r[9]], [i, i], color="#bcd3e6", lw=8, solid_capstyle="round", label="80% range" if i == 0 else None)
ax.scatter([r[3] for r in data], range(len(data)), color="#1b6ca8", label="Predicted before testing", zorder=3)
ax.scatter([r[2] for r in data], range(len(data)), color="#d95f02", marker="D", label="Measured on the T4", zorder=3)
ax.set_yticks(range(len(data)), [f"{r[0].replace('-Instruct', '').replace('Meta-', '')}, {r[1]} at once" for r in data])
ax.invert_yaxis(); ax.spines[["top", "right"]].set_visible(False)
ax.set(xscale="log", xlabel="Output tokens/s (log scale)", title="Predicted vs measured speed on a real T4")
ax.set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"]); ax.minorticks_off(); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("charts/5_t4_predicted_vs_actual.png", dpi=160)
