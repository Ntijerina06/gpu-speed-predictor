"""Small demo: pick a GPU and a model, get a predicted speed.   streamlit run app.py"""
import duckdb
import numpy as np
import pandas as pd
import streamlit as st
from features import LABELS, load
from ranges import forest

specs = duckdb.sql("SELECT gpu_id, memory_gb, bandwidth_gbs, fp16_tflops FROM 'data/gpu_specs.csv' WHERE fp16_tflops IS NOT NULL").df().set_index("gpu_id")
sizes = duckdb.sql("SELECT model_id, params_b, active_params_b FROM 'data/model_specs.csv'").df().set_index("model_id")

st.title("GPU Speed Predictor")
gpu = st.selectbox("GPU (its own results are hidden from the model)", specs.index)
model = st.selectbox("Language model", LABELS["model_id"])
scenario = st.selectbox("Workload", LABELS["scenario"])
bits = st.radio("Bits per weight", [4, 8, 16], index=1, horizontal=True)
gpus = st.number_input("GPUs in the system", 1, 72, 8)

g, m = specs.loc[gpu], sizes.loc[model]
row = pd.DataFrame([{"model_id": model, "scenario": scenario, "log_bandwidth": np.log2(g.bandwidth_gbs), "log_fp16": np.log2(g.fp16_tflops),
                     "log_memory": np.log2(g.memory_gb), "log_params": np.log2(m.params_b), "log_active": np.log2(m.active_params_b),
                     "log_bits": np.log2(bits), "log_gpus": np.log2(gpus), "round_no": 2, "is_open": 0}])
needed = m.params_b * bits / 8
if needed > g.memory_gb * gpus:
    st.error(f"The weights need {needed:.0f} GB, but this system has {g.memory_gb * gpus:.0f} GB. No prediction.")
else:
    train = load()
    speed = 2 ** forest(train[train.gpu_id != gpu], [row])[0][0]
    st.metric("Predicted tokens per second, per GPU", f"{speed:,.0f}")
    st.caption(f"80% range: about {speed / 1.7:,.0f} to {speed * 1.7:,.0f}. For fully loaded servers; light loads run slower.")
