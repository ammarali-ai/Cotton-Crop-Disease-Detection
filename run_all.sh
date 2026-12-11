#!/bin/bash
# Reproduce every number and figure: download -> clean/split -> audit -> train -> summarise -> figures -> tests.
# CPU only. Expect roughly 3 hours on a 4-core machine (deep models dominate).
set -e
cd "$(dirname "$0")"
python3 src/download_data.py --out data_raw
[ -f data/splits.csv ] || python3 src/prepare_data.py --parquet data_raw/sar_cld_raw.parquet --out data
python3 src/leakage_check.py
./run_queue.sh
python3 src/group_bootstrap.py
python3 src/compare.py
python3 src/make_figures.py
python3 -m pytest -q tests
