"""Rebuild the whole Stage 1 database:  python build.py"""
import hashlib, pathlib, urllib.request
import duckdb

RAW = pathlib.Path("data/raw")
URL = "https://raw.githubusercontent.com/mlcommons/inference_results_{}/main/summary_results.json"
# Fingerprints of the files used here. If MLCommons edits a file, we find out.
SHA256 = {
    "v5.0": "5a9edf18b4272a85eaac8e15a96680b1562dee73d2fdae95efdfcd29ca63e570",
    "v5.1": "68c19b46cf5a87f535beae81154d61c3d981fe850ae3d09af530c769b6e0cc68",
    "v6.0": "52fa813a27834e8de38eca9fd381688df1cf9cd95020d2bd9e951f6cc16384ae",
}

RAW.mkdir(parents=True, exist_ok=True)
for version, expected in SHA256.items():
    path = RAW / f"{version}.json"
    if not path.exists():
        urllib.request.urlretrieve(URL.format(version), path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        print(f"WARNING: {version}.json has changed since this project was built")

con = duckdb.connect("mlperf.duckdb")
for script in sorted(pathlib.Path("sql").glob("*.sql")):
    print("running", script)
    con.execute(script.read_text())

print(con.sql("SELECT status, count(*) AS n_rows FROM token_rows GROUP BY ALL ORDER BY n_rows DESC"))
print(con.sql("FROM checks"))
con.execute("COPY clean_results TO 'data/clean_results.csv' (HEADER)")

failed = con.execute("SELECT count(*) FROM checks WHERE bad_rows > 0").fetchone()[0]
if failed:
    raise SystemExit(f"{failed} check(s) failed")
print("All checks passed. Wrote data/clean_results.csv")
