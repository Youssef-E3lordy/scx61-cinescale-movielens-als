#!/usr/bin/env bash
# Benchmark harness: training time against data size and against parallelism.
#
#   bash benchmarks/run_benchmarks.sh                  # local[N] sweep on the sample
#   MODE=cluster bash benchmarks/run_benchmarks.sh     # the real 3-node cluster
#   DATASETS="100k 1m" WORKERS="1 2 4" RUNS=3 bash benchmarks/run_benchmarks.sh
#
# Results are appended to benchmarks/results.csv. Nothing is invented here: a
# row exists only if the run behind it actually finished.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-local}"                 # local | cluster
DATASETS="${DATASETS:-sample 100k 1m 10m}"
WORKERS="${WORKERS:-1 2 4 6}"
RUNS="${RUNS:-3}"
FACTORS="${FACTORS:-10}"
ITERS="${ITERS:-15}"
REG="${REG:-0.5}"
OUT="benchmarks/results.csv"
WORKDIR="benchmarks/.work"
mkdir -p "$WORKDIR"

[ -f "$OUT" ] || echo "path,dataset,rows,master,workers,run,seconds,rmse,note" > "$OUT"

path_for() {
  case "$1" in
    sample) echo "data/sample/ratings.csv" ;;
    100k)   echo "data/ml-100k/ratings.csv" ;;
    1m)     echo "data/ml-1m/ratings.csv" ;;
    10m)    echo "data/ml-10m/ratings.csv" ;;
    *) echo "" ;;
  esac
}

rows_for() { # count data rows, header excluded
  local f="$1"
  echo $(( $(wc -l < "$f") - 1 ))
}

submit() { # master csv workers
  if [ "$MODE" = "cluster" ]; then
    docker compose exec -T spark-master spark-submit --master "$1" \
      /opt/cinescale/src/distributed/als_spark.py --ratings "/opt/cinescale/$2" \
      --factors "$FACTORS" --iterations "$ITERS" --reg "$REG"
  else
    spark-submit --master "$1" src/distributed/als_spark.py --ratings "$2" \
      --factors "$FACTORS" --iterations "$ITERS" --reg "$REG"
  fi
}

echo "mode=$MODE datasets=[$DATASETS] workers=[$WORKERS] runs=$RUNS"
echo "results -> $OUT"

for ds in $DATASETS; do
  csv="$(path_for "$ds")"
  if [ -z "$csv" ] || [ ! -s "$csv" ]; then
    echo "SKIP $ds: $csv not present (run data/download.sh)" >&2
    continue
  fi
  rows="$(rows_for "$csv")"

  # Single-machine reference for this dataset.
  for run in $(seq 1 "$RUNS"); do
    log="$WORKDIR/serial-$ds-$run.log"
    echo "== serial $ds run $run"
    python3 src/serial/als_serial.py --ratings "$csv" --factors "$FACTORS" \
      --iterations "$ITERS" --reg "$REG" > "$log"
    secs=$(awk '/train time/ {print $4}' "$log")
    rmse=$(awk '/test RMSE/ {print $4}' "$log")
    echo "serial,$ds,$rows,local[1],1,$run,$secs,$rmse,serial_baseline" >> "$OUT"
  done

  # Parallelism sweep.
  for w in $WORKERS; do
    if [ "$MODE" = "cluster" ]; then master="spark://spark-master:7077"; else master="local[$w]"; fi
    for run in $(seq 1 "$RUNS"); do
      log="$WORKDIR/spark-$ds-$w-$run.log"
      echo "== spark $ds workers=$w run $run ($master)"
      submit "$master" "$csv" "$w" > "$log" 2>&1 || { echo "FAILED: see $log" >&2; continue; }
      secs=$(awk '/train time/ {print $4}' "$log")
      rmse=$(awk '/test RMSE/ {print $4}' "$log")
      echo "spark,$ds,$rows,$master,$w,$run,$secs,$rmse," >> "$OUT"
    done
  done
done

echo "done. $(($(wc -l < "$OUT") - 1)) result rows in $OUT"
echo "next: python3 scripts/make_charts.py   # regenerates docs/speedup.png"
