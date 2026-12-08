#!/usr/bin/env bash
# Convenience wrapper for the common commands. `make` calls the same targets.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-help}" in
  up)          docker compose up -d --build ;;
  down)        docker compose down ;;
  ps)          docker compose ps ;;
  sample)      test -s data/sample/ratings.csv && echo "sample ok: $(wc -l < data/sample/ratings.csv) lines" ;;
  serial)      python3 src/serial/als_serial.py --ratings data/sample/ratings.csv ;;
  distributed) docker compose exec spark-master \
                 spark-submit --master spark://spark-master:7077 \
                 /opt/cinescale/src/distributed/als_spark.py \
                 --ratings /opt/cinescale/data/sample/ratings.csv ;;
  test)        python3 -m unittest tests.test_correctness -v ;;
  bench)       bash benchmarks/run_benchmarks.sh ;;
  *)           sed -n '2,20p' run.sh; exit 1 ;;
esac
