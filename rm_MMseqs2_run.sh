#!/usr/bin/env bash
#
# rm_MMseqs2_run.sh
# -----------------
# Quick cleanup script. Removes all artifacts produced by run_MMseqs2.sh
# so you can re-run experiments easily without stale results or huge DBs.

set -euo pipefail

rm -rf tmp
rm -rf db
rm -rf results*
rm -rf summary.txt

echo "Cleanup complete."