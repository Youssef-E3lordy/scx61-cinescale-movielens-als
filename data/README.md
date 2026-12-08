# Data

## What is committed

`sample/ratings.csv` — a small offline sample, committed so `make serial`, `make distributed` and `make test` run without a network download. It is a subset of the MovieLens 100K ratings in the standard `userId,movieId,rating,timestamp` layout, chosen so the file stays well under 5 MB. Provenance and the exact row count are in `sample/README.md`.

## What is downloaded

Full datasets are not committed (they are large and they are GroupLens' to distribute):

| Dataset | Ratings | Download |
|---------|---------|----------|
| MovieLens 100K | 100,000 | `bash data/download.sh 100k` |
| MovieLens 1M | 1,000,209 | `bash data/download.sh 1m` |
| MovieLens 10M | 10,000,054 | `bash data/download.sh 10m` |

Each one lands in `data/ml-*/ratings.csv`, in the same column layout as the sample, so every script reads the same format regardless of size. `download.sh` converts the `::`-separated `.dat` files that 1M and 10M ship with.

```bash
bash data/download.sh            # all three
bash data/download.sh 100k 1m    # a subset
```

## Format

```
userId,movieId,rating,timestamp
1,1,5.0,881250949
```

## Why both a sample and the full sets

The sample is the demo and the correctness fixture: fast, offline, deterministic. The full sets are the measurement: the extension's whole point is how training time moves from 100K to 1M to 10M ratings, which needs the real sizes.
