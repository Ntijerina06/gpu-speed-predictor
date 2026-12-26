"""Stage 4a: a small PyTorch network on the same unseen-GPU folds as train.py.   python neural_net.py"""
import itertools
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from features import Inputs, load, pct_error

torch.set_num_threads(4)

def fit_predict(train, test, target, weight_decay, seeds):
    inputs = Inputs().fit(train)
    offset = inputs.formula if target == "gap" else (lambda df: np.zeros(len(df)))
    x, y = inputs.table(train), (train.log2_speed - offset(train)).to_numpy()
    mean, std = x.mean(0), x.std(0) + 1e-6          # scaling learned from training rows only
    to_tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    x_train, x_test = to_tensor((x - mean) / std), to_tensor((inputs.table(test) - mean) / std).clamp(-4, 4)
    y_train = to_tensor((y - y.mean()) / y.std())
    predictions = []
    for seed in range(seeds):                       # average several networks, because one is noisy
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        optimiser = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=weight_decay)
        for _ in range(300):
            optimiser.zero_grad()
            torch.nn.functional.smooth_l1_loss(net(x_train).squeeze(1), y_train).backward()
            optimiser.step()
        net.eval()
        with torch.no_grad():
            predictions.append(net(x_test).squeeze(1).numpy())
    return np.mean(predictions, axis=0) * y.std() + y.mean() + offset(test)

def tune(train):
    best = None
    for target, weight_decay in itertools.product(["speed", "gap"], [0.01, 1.0]):
        miss = np.zeros(len(train))
        for a, b in GroupKFold(3).split(train, groups=train.gpu_id):
            miss[b] = np.abs(fit_predict(train.iloc[a], train.iloc[b], target, weight_decay, 1) - train.log2_speed.iloc[b])
        score = train.assign(miss=miss).groupby("gpu_id").miss.mean().mean()
        if best is None or score < best[0]:
            best = (score, target, weight_decay)
    return best[1:]

if __name__ == "__main__":
    df = load()
    out = np.zeros(len(df))
    for a, b in LeaveOneGroupOut().split(df, groups=df.gpu_id):
        target, weight_decay = tune(df.iloc[a])
        out[b] = fit_predict(df.iloc[a], df.iloc[b], target, weight_decay, 5)
        print(df.gpu_id.iloc[b[0]], target, weight_decay, round(np.median(pct_error(out[b], df.log2_speed.iloc[b])), 1), flush=True)
    pd.DataFrame({"row_id": df.row_id, "neural net|unseen_gpu": out}).to_csv("data/predictions_nn.csv", index=False)
    print("neural net, unseen GPUs:", round(np.median(pct_error(out, df.log2_speed)), 1), "% median error")
