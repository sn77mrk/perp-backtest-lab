#!/usr/bin/env bash
# Install, test, and re-run the experiments (about 30 s). Results land in results/.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -q -e ".[dev]"
python3 -m pytest -q
python3 -m perp_lab.run_experiment --days 4 --seed 7 --out results > /dev/null
python3 -m perp_lab.run_experiment --days 2 --seeds 7 8 9 11 --out results
python3 scripts/make_report.py
