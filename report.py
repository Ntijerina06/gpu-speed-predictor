"""Stages 3-4: one honest scoreboard and the headline chart.   python report.py"""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from features import pct_error

df = pd.read_csv("data/predictions_trees.csv").merge(pd.read_csv("data/predictions_nn.csv"), on="row_id")
same = df[df.scaled_log2.notna()].copy()          # the 867 rows every method can score
METHODS = {"Typical speed for that model": "typical_log2", "Formula, one constant per model": "scaled_log2",
           "Ridge": "ridge|unseen_gpu", "Neural network (PyTorch)": "neural net|unseen_gpu",
           "Gradient boosting": "gradient boosting|unseen_gpu", "Random forest": "random forest|unseen_gpu"}
errors = pd.DataFrame({name: pct_error(same[col], same.log2_speed) for name, col in METHODS.items()}, index=same.index)
table = pd.DataFrame({"median error %": errors.median(), "typical GPU %": errors.groupby(same.gpu_id).median().median()})
table["random split %"] = [None, None] + [np.median(pct_error(same[f"{m}|random"], same.log2_speed)) if f"{m}|random" in same else None
                           for m in ["ridge", "neural net", "gradient boosting", "random forest"]]
print(table.round(1).to_string())

# Would the win over the formula survive a different set of GPUs? Redraw the GPUs 2,000 times.
rng, groups = np.random.default_rng(0), [g.to_numpy() for _, g in errors[["Random forest", "Formula, one constant per model"]].groupby(same.gpu_id)]
gaps = []
for _ in range(2000):
    sample = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
    gaps.append(np.median(sample[:, 1]) - np.median(sample[:, 0]))
print(f"forest beats formula by {errors.iloc[:, 1].median() - errors.iloc[:, 5].median():.1f} points; "
      f"90% interval {np.quantile(gaps, .05):.1f} to {np.quantile(gaps, .95):.1f}; wins in {100 * np.mean(np.array(gaps) > 0):.0f}% of redraws")

unseen, random = errors["Random forest"].median(), table.loc["Random forest", "random split %"]
print(f"accuracy gap hidden by random splitting: {unseen:.1f}% / {random:.1f}% = {unseen / random:.1f}x")

fig, ax = plt.subplots(figsize=(8, 4.6))
names, values = ["Random forest,\nrandom split (misleading)"] + list(METHODS)[::-1], [random] + list(errors.median())[::-1]
bars = ax.barh(names, values, color=["#bbbbbb", "#d95f02"] + ["#1b6ca8"] * 3 + ["#888888"] * 2)
ax.bar_label(bars, [f"{v:.1f}%" for v in values], padding=3); ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.set(xlabel="Median error on GPUs the model has never seen (grey bar at top: seen GPUs)", title="Predicting LLM speed on unseen GPUs")
fig.tight_layout(); fig.savefig("charts/4_model_comparison.png", dpi=160)
