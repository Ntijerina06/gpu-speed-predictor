"""Stage 2: answer five questions with SQL, score the baselines, draw three charts.   python explore.py"""
from pathlib import Path
import duckdb
import matplotlib.pyplot as plt

con = duckdb.connect("mlperf.duckdb", read_only=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "savefig.dpi": 160})

for path in sorted(Path("explore").glob("*.sql")):
    query = path.read_text()
    print(query.splitlines()[0].removeprefix("-- "))
    print(con.sql(query))

# Compare all three only on rows where all three exist.
SCORED = "FROM baselines WHERE scaled_log2 IS NOT NULL AND formula_log2 IS NOT NULL"
print("Baseline scores: percent error on GPUs the baseline has not seen")
print(con.sql(f"""
    WITH long AS (
        UNPIVOT (SELECT gpu_id, typical_error_pct, formula_error_pct, scaled_error_pct {SCORED})
        ON typical_error_pct, formula_error_pct, scaled_error_pct INTO NAME baseline VALUE error
    ), per_gpu AS (SELECT baseline, gpu_id, median(error) AS e FROM long GROUP BY ALL)
    SELECT baseline, count(*) AS n_rows, round(median(error), 1) AS median_error_pct,
           (SELECT round(median(e), 1) FROM per_gpu p WHERE p.baseline = long.baseline) AS median_gpu_error_pct
    FROM long GROUP BY ALL ORDER BY median_error_pct"""))

# Chart 1: does memory bandwidth explain speed?
LABEL_POSITION = {   # nudge crowded labels: x, y, side
    ("GB300", 4): (7, 2, "left"), ("B300-SXM-270GB", 4): (-7, 2, "right"), ("B200-SXM-180GB", 4): (-7, -7, "right"),
    ("GB200", 4): (7, 3, "left"), ("MI355X", 4): (7, -6, "left"), ("H100-SXM-80GB", 8): (-7, -1, "right"),
    ("H200-SXM-141GB", 8): (-7, 3, "right"), ("GH200-144GB", 8): (0, 8, "center"),
    ("H200-NVL-141GB", 8): (-7, -6, "right"), ("GH200-96GB", 8): (-7, -4, "right"), ("MI300X", 8): (7, -6, "left"),
    ("Arc Pro B60", 4): (7, -8, "left"),
}
fig, ax = plt.subplots(figsize=(9, 6.5))
for bits, colour, label in [(4, "#d95f02", "4-bit weights"), (8, "#1b6ca8", "8-bit weights")]:
    points = con.execute("""
        SELECT gpu_id, bandwidth_gbs, median(tokens_per_s_per_gpu) FROM clean_results JOIN gpu_specs USING (gpu_id)
        WHERE model_id = 'llama2-70b' AND scenario = 'Offline' AND division = 'closed' AND weight_bits = ?
        GROUP BY ALL""", [bits]).fetchall()
    ax.scatter([p[1] for p in points], [p[2] for p in points], color=colour, label=label, s=40, zorder=3)
    for gpu, x, y in points:
        dx, dy, ha = LABEL_POSITION.get((gpu, bits), (7, -3, "left"))
        ax.annotate(gpu.split("-SXM")[0].replace(" Server", "") + (" (8-bit)" if gpu == "MI355X" and bits == 8 else ""), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha)
ax.set(xscale="log", yscale="log", xlabel="Memory bandwidth (GB/s, log scale)", ylabel="Tokens/s per GPU (log scale)",
       title="More memory bandwidth means more speed, but precision matters too\nLlama 2 70B, Offline")
ax.set_xlim(400, 11000)
ax.set_xticks([500, 1000, 2000, 4000, 8000], ["500", "1,000", "2,000", "4,000", "8,000"]); ax.minorticks_off()
ax.set_yticks([500, 1000, 2000, 5000, 10000], ["500", "1,000", "2,000", "5,000", "10,000"])
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("charts/1_speed_vs_bandwidth.png"); plt.close(fig)

# Chart 2: the cost of a response-time limit (question 2).
rows = con.sql(Path("explore/2_latency_cost.sql").read_text()).fetchall()
rows.sort(key=lambda r: r[3])
fig, ax = plt.subplots(figsize=(8, 4.8))
colours = {"Server": "#1b6ca8", "Interactive": "#d95f02"}
bars = ax.barh([f"{r[0]}  ({r[1]})" for r in rows], [r[3] for r in rows], color=[colours[r[1]] for r in rows])
ax.bar_label(bars, [f"{r[3]:.0f}%" for r in rows], padding=3, fontsize=9)
ax.axvline(100, color="grey", lw=1, ls="--")
ax.set(xlim=(0, 110), xlabel="Speed as a share of Offline speed on the same system (median)",
       title="Fast-response limits cost big models the most speed")
fig.tight_layout(); fig.savefig("charts/2_latency_cost.png"); plt.close(fig)

# Chart 3: how wrong are the baselines on each unseen GPU?
rows = con.execute(f"""SELECT gpu_id, count(*), median(typical_error_pct), median(scaled_error_pct)
                       {SCORED} GROUP BY 1 ORDER BY median(scaled_error_pct) DESC""").fetchall()
fig, ax = plt.subplots(figsize=(8, 7))
for i, (gpu, n, typical, scaled) in enumerate(rows):
    ax.plot([typical, scaled], [i, i], color="#cccccc", zorder=1)
ax.scatter([r[2] for r in rows], range(len(rows)), color="#999999", label="Typical speed for that model", zorder=2)
ax.scatter([r[3] for r in rows], range(len(rows)), color="#1b6ca8", label="Formula, one constant per model", zorder=3)
ax.axvline(0.8, color="#d95f02", ls="--", lw=1.2, label="Typical gap between vendors on the same GPU")
ax.set_yticks(range(len(rows)), [f"{r[0]}  (n={r[1]})" for r in rows])
ax.set(xscale="log", xlabel="Median error on the unseen GPU (log scale)", title="How wrong simple baselines are on GPUs they haven't seen")
ax.set_xticks([1, 10, 100, 1000, 10000], ["1%", "10%", "100%", "1,000%", "10,000%"])
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=1)
fig.tight_layout(); fig.savefig("charts/3_baseline_error_by_gpu.png"); plt.close(fig)
print("Saved 3 charts in charts/")
