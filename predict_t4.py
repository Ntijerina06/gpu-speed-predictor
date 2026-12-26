"""Stage 6a: predict T4 speeds BEFORE benchmarking. Commit the output first.   python predict_t4.py"""
import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from features import load
from ranges import forest, half_width

# name, model in training data (if any), billions of parameters, bits per weight
SETUPS = [("Qwen/Qwen2.5-1.5B-Instruct", None, 1.54, 16), ("Qwen/Qwen2.5-3B-Instruct", None, 3.09, 16),
          ("Qwen/Qwen2.5-7B-Instruct-AWQ", None, 7.61, 4), ("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "llama3.1-8b", 8.0, 4)]
bandwidth, fp16, memory = duckdb.sql("SELECT bandwidth_gbs, fp16_tflops, memory_gb FROM 'data/gpu_specs.csv' WHERE gpu_id = 'T4'").fetchall()[0]

train = load()
new = pd.DataFrame([{"setup": name, "model_id": known or "not in training data", "scenario": "Offline",
                     "log_bandwidth": np.log2(bandwidth), "log_fp16": np.log2(fp16), "log_memory": np.log2(memory),
                     "log_params": np.log2(size), "log_active": np.log2(size), "log_bits": np.log2(bits),
                     "log_gpus": 0.0, "round_no": 2, "is_open": 1} for name, known, size, bits in SETUPS])
new["predicted"] = forest(train, [new])[0]

misses = []                                            # how wrong the forest was on each unseen GPU
for a, b in LeaveOneGroupOut().split(train, groups=train.gpu_id):
    misses.append(np.abs(forest(train.iloc[a], [train.iloc[b]])[0] - train.log2_speed.iloc[b].to_numpy()))
for level in (80, 90):
    w = half_width(misses, level / 100)
    new[f"low_{level}"], new[f"high_{level}"] = 2 ** (new.predicted - w), 2 ** (new.predicted + w)
new["predicted_tokens_per_s"] = 2 ** new.predicted

rows = new.loc[new.index.repeat(2)].assign(concurrency=[4, 32] * len(new))
rows[["setup", "concurrency", "predicted_tokens_per_s", "low_80", "high_80", "low_90", "high_90"]].round(1).to_csv("data/t4_predictions.csv", index=False)
print(rows[["setup", "concurrency", "predicted_tokens_per_s", "low_80", "high_80", "low_90", "high_90"]].round(1).to_string(index=False))
