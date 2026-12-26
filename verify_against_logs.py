"""Do the published speeds match the raw MLPerf logs?

    python verify_against_logs.py [number_of_rows]
"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen
import duckdb

n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 120
con = duckdb.connect("mlperf.duckdb", read_only=True)

# Sorting by md5 gives a random-looking sample that is the same on every run.
rows = con.execute("""
    SELECT version, ID, Submitter, UsedModel, Scenario, Location, Performance_Result
    FROM raw_results
    WHERE Performance_Units = 'Tokens/s' AND Accelerator <> ''
    ORDER BY md5(concat(ID, UsedModel, Scenario))
    LIMIT ?""", [n_rows]).fetchall()


def log_speed(row):
    version, location = row[0], row[5]
    folder = location.removeprefix("./").removesuffix("/performance/run_1")
    url = (f"https://raw.githubusercontent.com/mlcommons/inference_results_{version}/main/"
           f"{quote(folder)}/performance/run_1/mlperf_log_summary.txt")
    text = urlopen(url, timeout=60).read().decode()
    # Offline logs say "Tokens per second", Server logs "Completed tokens per second".
    return float(re.search(r"^(?:Completed t|T)okens per second[^:]*:\s*([\d.e+]+)", text, re.M)[1])


with ThreadPoolExecutor(8) as pool:
    speeds = list(pool.map(log_speed, rows))

different = [(row, speed) for row, speed in zip(rows, speeds) if abs(speed / row[6] - 1) > 0.001]
print(f"{len(rows) - len(different)} of {len(rows)} rows match their raw log to within 0.1%")
for row, speed in different:
    print("  differs:", *row[:5], "| published", row[6], "| log", speed)
