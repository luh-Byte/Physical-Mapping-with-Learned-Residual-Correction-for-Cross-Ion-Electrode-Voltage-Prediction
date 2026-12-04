#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/raw data/processed data/meta reports

python -m battery_crystalformer.data_download.mp_battery --batch-size 500 --sleep-seconds 0.2 --max-retries 3 --out-dir .
python -m battery_crystalformer.data_download.eda --data-dir data/processed --reports-dir reports

echo "All steps completed."
