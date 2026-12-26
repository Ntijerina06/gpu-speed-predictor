"""Turn clean_results into model inputs. Everything learned from data is learned from training rows only."""
import duckdb
import numpy as np

NUMBERS = ["log_bandwidth", "log_fp16", "log_memory", "log_params", "log_active", "log_bits",
           "log_gpus", "log_split", "round_no", "is_open"]
LABELS = {
    "model_id": ["deepseek-r1", "gpt-j-6b", "gpt-oss-120b", "llama2-70b", "llama3-70b",
                 "llama3.1-405b", "llama3.1-8b", "mixtral-8x7b"],
    "scenario": ["Offline", "Server", "Interactive"],
}

def load():
    con = duckdb.connect("mlperf.duckdb", read_only=True)
    return con.execute("""
        SELECT b.row_id, c.gpu_id, c.model_id, c.scenario, c.submitter, g.architecture,
               log2(bandwidth_gbs) AS log_bandwidth, log2(fp16_tflops) AS log_fp16, log2(memory_gb) AS log_memory,
               -- the pruned 405B has no published size, so use the unpruned size as a stand-in
               log2(coalesce(params_b, 405)) AS log_params, log2(coalesce(active_params_b, 405)) AS log_active,
               log2(weight_bits) AS log_bits, log2(c.n_gpus) AS log_gpus,
               CASE c.round WHEN 'v5.0' THEN 0 WHEN 'v5.1' THEN 1 ELSE 2 END AS round_no,
               (c.division = 'open')::INT AS is_open,
               c.log2_speed, b.typical_log2, b.scaled_log2
        FROM baselines b JOIN clean_results c USING (round, result_id, gpu_id, model_id, scenario, n_gpus, log2_speed)
        JOIN gpu_specs g USING (gpu_id) JOIN model_specs USING (model_id)
        ORDER BY row_id""").df()

class Inputs:
    """Fills missing values and builds the number table. fit() only ever sees training rows."""
    def fit(self, df):
        self.bits = df.log_bits.median()
        self.fp16_per_bandwidth = (df.log_fp16 - df.log_bandwidth).median()
        return self

    def formula(self, df):
        """The Stage 2 formula: geometric mean of the memory limit and the compute limit, in log2."""
        bits = df.log_bits.fillna(self.bits)
        fp16 = df.log_fp16.fillna(df.log_bandwidth + self.fp16_per_bandwidth)
        return (0.5 * (df.log_bandwidth - df.log_active - bits + 3)
                + 0.5 * (fp16 + np.log2(1000) - 1 - df.log_active)).to_numpy()

    def table(self, df):
        d = df.copy()
        d["log_bits"] = d.log_bits.fillna(self.bits)
        d["log_fp16"] = d.log_fp16.fillna(d.log_bandwidth + self.fp16_per_bandwidth)
        # how many GPUs the weights must be spread over (0 = fits on one)
        d["log_split"] = (d.log_params + d.log_bits - 3 - d.log_memory).clip(lower=0)
        labels = [(d[col] == value).astype(float) for col, values in LABELS.items() for value in values]
        return np.column_stack([d[NUMBERS].to_numpy(float), *labels, self.formula(df)])

def pct_error(predicted_log2, actual_log2):
    return 100 * np.abs(2.0 ** (np.asarray(predicted_log2) - np.asarray(actual_log2)) - 1)
