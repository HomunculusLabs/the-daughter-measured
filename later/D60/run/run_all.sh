#!/usr/bin/env bash
# Rebuilds output.txt from the files already in mirror/ (no network). The two fetch scripts ran once; their logs are included.
set -euo pipefail
cd "$(dirname "$0")"
PY="$HOME/Projects/daughter-eim1/.venv/bin/python"
nice -n 15 "$PY" compare.py > compare-out.txt
nice -n 15 "$PY" report.py > report-out.txt
{ echo "FETCH LOGS (fetch.py, fetch_more.py; huggingface.co only)"; cat mirror/fetch-log.txt mirror/fetch-more-log.txt; cat compare-out.txt report-out.txt; } > output.txt
rm compare-out.txt report-out.txt
wc output.txt
