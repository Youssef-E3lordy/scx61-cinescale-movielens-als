#!/usr/bin/env bash
# Fetch the MovieLens datasets used by the benchmark and normalise them to
# data/ml-<size>/ratings.csv (userId,movieId,rating,timestamp).
#
#   bash data/download.sh            # all three
#   bash data/download.sh 100k 1m    # a subset
set -euo pipefail
cd "$(dirname "$0")"

BASE="https://files.grouplens.org/datasets/movielens"
SIZES=("$@")
if [ ${#SIZES[@]} -eq 0 ]; then SIZES=(100k 1m 10m); fi

fetch() { # url dest
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then wget -q "$1" -O "$2"
  else echo "need curl or wget" >&2; exit 1; fi
}

convert_dat() { # in.dat out.csv  (:: separated)
  python3 - "$1" "$2" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding="latin-1") as f, open(dst, "w", encoding="utf-8") as out:
    out.write("userId,movieId,rating,timestamp\n")
    for line in f:
        parts = line.rstrip("\n").split("::")
        if len(parts) < 4:
            continue
        out.write(",".join(parts[:4]) + "\n")
PY
}

for size in "${SIZES[@]}"; do
  case "$size" in
    100k)
      out="ml-100k"; zip="ml-100k.zip"
      [ -s "$out/ratings.csv" ] && { echo "100k already present"; continue; }
      echo "downloading MovieLens 100K..."
      fetch "$BASE/$zip" "$zip"
      rm -rf "$out"; unzip -q -o "$zip"
      python3 - "$out/u.data" "$out/ratings.csv" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
with open(src) as f, open(dst, "w") as out:
    out.write("userId,movieId,rating,timestamp\n")
    for line in f:
        u, m, r, t = line.split("\t")
        out.write(f"{u},{m},{float(r):.1f},{t}\n")
PY
      rm -f "$zip"; echo "100k -> $out/ratings.csv"
      ;;
    1m|10m)
      out="ml-$size"; zip="ml-$size.zip"
      [ -s "$out/ratings.csv" ] && { echo "$size already present"; continue; }
      echo "downloading MovieLens ${size^^}..."
      fetch "$BASE/$zip" "$zip"
      rm -rf "$out"; unzip -q -o "$zip"
      convert_dat "$out/ratings.dat" "$out/ratings.csv"
      rm -f "$zip"; echo "$size -> $out/ratings.csv ($(wc -l < "$out/ratings.csv") lines)"
      ;;
    *)
      echo "unknown dataset: $size (use 100k, 1m, 10m)" >&2; exit 2 ;;
  esac
done

echo "done."
