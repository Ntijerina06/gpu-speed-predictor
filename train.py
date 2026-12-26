"""Stage 3: ridge, random forest and gradient boosting on unseen GPUs.   python train.py

Every score comes from rows the model never saw. Settings are chosen inside the training rows only.
"""
import itertools, json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import Inputs, load, pct_error

MODELS = {
    "ridge": (lambda alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha)), {"alpha": [0.1, 1, 10, 100]}),
    "random forest": (lambda **s: RandomForestRegressor(100, random_state=0, **s),
                      {"min_samples_leaf": [1, 5], "max_features": [0.33, 1.0]}),
    "gradient boosting": (lambda **s: HistGradientBoostingRegressor(max_iter=150, random_state=0, **s),
                          {"max_leaf_nodes": [4, 12], "learning_rate": [0.05, 0.1]}),
}

def split_rows(splitter, df):
    """Random splits ignore which GPU a row came from; the others keep each GPU together."""
    return splitter.split(df) if isinstance(splitter, KFold) else splitter.split(df, groups=df.gpu_id)

def fit_predict(make, settings, target, train, test):
    """target 'speed' learns speed itself; 'gap' learns how far speed sits from the formula."""
    inputs = Inputs().fit(train)
    offset = inputs.formula if target == "gap" else (lambda df: 0)
    model = make(**settings).fit(inputs.table(train), train.log2_speed - offset(train))
    return model.predict(inputs.table(test)) + offset(test)

def tune(make, grid, train, splitter):
    """Best settings by average error in log2 units, with every GPU counting equally."""
    best = None
    for target, *values in itertools.product(["speed", "gap"], *grid.values()):
        settings = dict(zip(grid, values))
        miss = np.zeros(len(train))
        for a, b in split_rows(splitter, train):
            miss[b] = np.abs(fit_predict(make, settings, target, train.iloc[a], train.iloc[b]) - train.log2_speed.iloc[b])
        score = train.assign(miss=miss).groupby("gpu_id").miss.mean().mean()
        if best is None or score < best[0]:
            best = (score, target, settings)
    return best[1], best[2]

def out_of_sample(name, df, outer, inner):
    make, grid = MODELS[name]
    predicted, chosen = np.zeros(len(df)), []
    for a, b in split_rows(outer, df):
        target, settings = tune(make, grid, df.iloc[a], inner)
        predicted[b] = fit_predict(make, settings, target, df.iloc[a], df.iloc[b])
        chosen.append(f"{target} {settings}")
    return predicted, chosen

if __name__ == "__main__":
    df = load()
    settings_used = {}
    for name in MODELS:
        for split, outer, inner in [("unseen_gpu", LeaveOneGroupOut(), GroupKFold(5)),
                                    ("random", KFold(10, shuffle=True, random_state=0), KFold(5, shuffle=True, random_state=0))]:
            df[f"{name}|{split}"], chosen = out_of_sample(name, df, outer, inner)
            settings_used[f"{name}|{split}"] = max(set(chosen), key=chosen.count)
            print(name, split, round(np.median(pct_error(df[f"{name}|{split}"], df.log2_speed)), 1), settings_used[f"{name}|{split}"], flush=True)
    df.to_csv("data/predictions_trees.csv", index=False)
    json.dump(settings_used, open("data/settings.json", "w"), indent=2)
