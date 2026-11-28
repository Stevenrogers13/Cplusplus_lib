#!/usr/bin/env bash
# Build, test, benchmark and plot.   usage: ./run_all.sh [xtol] [max_iter] [deriv_weight]
set -e
cd "$(dirname "$0")"
XTOL=${1:-1e-12}; MAXIT=${2:-200}; W=${3:-1}
./build.sh
./build/test_transeq
mkdir -p results
./build/transeq_benchmark --out results --xtol "$XTOL" --max-iter "$MAXIT"
python3 python/analyze.py --results results --deriv-weight "$W"
echo "Done. See results/report.txt and results/plots/"
