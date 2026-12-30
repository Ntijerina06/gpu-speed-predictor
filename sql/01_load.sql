CREATE OR REPLACE TABLE raw_results AS
SELECT *
FROM read_json(
    ['data/raw/v5.0.json', 'data/raw/v5.1.json', 'data/raw/v6.0.json'],
    union_by_name = true,
    filename      = true,
    sample_size   = -1
);
