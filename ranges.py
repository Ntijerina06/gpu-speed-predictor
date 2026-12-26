"""Stage 4b: 90% prediction ranges for unseen GPUs, by conformal prediction.   python ranges.py

To judge GPU A, take each other GPU B, train without A or B, and see how far off B was.
The range for A is wide enough to cover 90% of those misses. A is never used to set its own range.
"""
import itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from features import Inputs, load

SETTINGS = dict(n_estimators=100, min_samples_leaf=1, max_features=0.33, random_state=0)   # train.py's usual choice

def forest(train, tests):
    inputs = Inputs().fit(train)
    model = RandomForestRegressor(**SETTINGS).fit(inputs.table(train), train.log2_speed - inputs.formula(train))
    return [model.predict(inputs.table(t)) + inputs.formula(t) for t in tests]

def half_width(misses_by_gpu, level=0.9):
    """Each GPU gets one equal vote. One extra vote counts as 'infinitely wrong', for the GPU we haven't seen."""
    votes = len(misses_by_gpu) + 1
    pairs = sorted((m, 1 / (votes * len(misses))) for misses in misses_by_gpu for m in misses)
    total = np.cumsum([w for _, w in pairs])
    return pairs[min(np.searchsorted(total, level), len(pairs) - 1)][0]

if __name__ == "__main__":
    df = load()
    rows = {g: df[df.gpu_id == g] for g in df.gpu_id.unique()}
    misses = {g: {} for g in rows}                          # misses[A][B]: how wrong B was, trained without A and B
    for a, b in itertools.combinations(rows, 2):
        train = df[~df.gpu_id.isin([a, b])]
        for test, other, p in zip((a, b), (b, a), forest(train, [rows[a], rows[b]])):
            misses[other][test] = np.abs(p - rows[test].log2_speed.to_numpy())
    df["predicted"], df["half_width"], df["half_width_80"] = 0.0, 0.0, 0.0
    for g in rows:
        df.loc[rows[g].index, "predicted"] = forest(df[df.gpu_id != g], [rows[g]])[0]
        df.loc[rows[g].index, "half_width"] = half_width(list(misses[g].values()))
        df.loc[rows[g].index, "half_width_80"] = half_width(list(misses[g].values()), 0.8)
    miss = (df.predicted - df.log2_speed).abs()
    for level, width in [(90, "half_width"), (80, "half_width_80")]:
        inside = miss <= df[width]
        print(f"{level}% range: covers {100 * inside.mean():.1f}% of rows, {100 * inside.groupby(df.gpu_id).mean().mean():.1f}% "
              f"averaged over GPUs; typical width: x or / {2 ** df[width].median():.2f}")
    df["inside"] = miss <= df.half_width
    df[["row_id", "gpu_id", "log2_speed", "predicted", "half_width", "half_width_80", "inside"]].to_csv("data/predictions_ranges.csv", index=False)
