#!/usr/bin/env python3
"""Single-process ALS baseline for CineScale.

This is the oracle: plain NumPy, one process, no distribution. The Spark job in
src/distributed/als_spark.py must reproduce its numbers on the same data, split
and hyper-parameters, which is what tests/test_correctness.py checks.

Usage:
    python3 src/serial/als_serial.py --ratings data/sample/ratings.csv

Reads a CSV with the header  userId,movieId,rating,timestamp  and prints a
timed result. Nothing is written to disk.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

MIN_RATING = 1.0
MAX_RATING = 5.0


def load_ratings(path: str | Path):
    """Load a ratings CSV and remap ids to dense 0..n-1 indices."""
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    if raw.size == 0:
        raise SystemExit(f"no ratings in {path}")
    user_ids = raw[:, 0].astype(np.int64)
    item_ids = raw[:, 1].astype(np.int64)
    ratings = raw[:, 2]

    uniq_users = np.unique(user_ids)
    uniq_items = np.unique(item_ids)
    u_map = {u: k for k, u in enumerate(uniq_users)}
    i_map = {i: k for k, i in enumerate(uniq_items)}
    users = np.fromiter((u_map[u] for u in user_ids), dtype=np.int64, count=len(user_ids))
    items = np.fromiter((i_map[i] for i in item_ids), dtype=np.int64, count=len(item_ids))
    return users, items, ratings, len(uniq_users), len(uniq_items)


def split(users, items, ratings, test_frac: float, seed: int):
    """Deterministic split.

    The same rule is duplicated in src/distributed/als_spark.py on purpose: both
    paths must see the identical train/test rows, and a shared import would make
    the Spark job depend on the serial package. Change one, change the other.
    """
    rng = np.random.default_rng(seed)
    n = len(ratings)
    order = rng.permutation(n)
    n_test = int(round(n * test_frac))
    test_idx = order[:n_test]
    train_idx = order[n_test:]
    return (
        (users[train_idx], items[train_idx], ratings[train_idx]),
        (users[test_idx], items[test_idx], ratings[test_idx]),
    )


def _by_entity(keys, other, values, n_entities):
    """Group `other`/`values` by `keys` (an integer array in 0..n_entities-1)."""
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    so = other[order]
    sv = values[order]
    starts = np.searchsorted(sk, np.arange(n_entities), side="left")
    ends = np.searchsorted(sk, np.arange(n_entities), side="right")
    return [(so[s:e], sv[s:e]) for s, e in zip(starts, ends)]


def train_als(users, items, ratings, n_users, n_items, factors=20, iterations=10,
              reg=0.1, seed=0):
    """Explicit-feedback ALS: alternate exact least-squares solves per user/item.

    Ratings are centred on their global mean before fitting, so the model only
    has to learn deviations from the average rating and the factor scales stay
    sane. Returns (P, Q, mu); a prediction is mu + P[u] . Q[i].
    """
    mu = float(np.mean(ratings))
    centered = ratings - mu
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.1, size=(n_users, factors))
    Q = rng.normal(0.0, 0.1, size=(n_items, factors))
    by_user = _by_entity(users, items, centered, n_users)
    by_item = _by_entity(items, users, centered, n_items)
    eye = np.eye(factors)

    for _ in range(iterations):
        for u, (idx, vals) in enumerate(by_user):
            if idx.size == 0:
                continue
            sub = Q[idx]
            P[u] = np.linalg.solve(sub.T @ sub + reg * eye, sub.T @ vals)
        for i, (idx, vals) in enumerate(by_item):
            if idx.size == 0:
                continue
            sub = P[idx]
            Q[i] = np.linalg.solve(sub.T @ sub + reg * eye, sub.T @ vals)
    return P, Q, mu


def rmse(users, items, ratings, P, Q, mu: float = 0.0, clip: bool = True) -> float:
    if len(ratings) == 0:
        return float("nan")
    pred = np.einsum("ij,ij->i", P[users], Q[items]) + mu
    if clip:
        pred = np.clip(pred, MIN_RATING, MAX_RATING)
    return float(np.sqrt(np.mean((pred - ratings) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-process ALS baseline")
    ap.add_argument("--ratings", default="data/sample/ratings.csv")
    ap.add_argument("--factors", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--reg", type=float, default=0.5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv-out", default=None, help="append one result row to this CSV")
    args = ap.parse_args()

    users, items, ratings, n_users, n_items = load_ratings(args.ratings)
    (tu, ti, tr), (vu, vi, vr) = split(users, items, ratings, args.test_frac, args.seed)

    t0 = time.perf_counter()
    P, Q, mu = train_als(tu, ti, tr, n_users, n_items, args.factors, args.iterations,
                         args.reg, args.seed)
    seconds = time.perf_counter() - t0

    test_rmse = rmse(vu, vi, vr, P, Q, mu)
    global_mean = float(np.mean(tr))
    base_rmse = float(np.sqrt(np.mean((global_mean - vr) ** 2)))

    print("CineScale serial ALS")
    print(f"  ratings file : {args.ratings}")
    print(f"  ratings      : {len(ratings)} ({len(tr)} train / {len(vr)} test)")
    print(f"  users/items  : {n_users} / {n_items}")
    print(f"  factors      : {args.factors}")
    print(f"  iterations   : {args.iterations}")
    print(f"  reg          : {args.reg}")
    print(f"  mean rating  : {mu:.3f}")
    print(f"  seed         : {args.seed}")
    print(f"  train time   : {seconds:.3f} s")
    print(f"  test RMSE    : {test_rmse:.4f}")
    print(f"  baseline RMSE: {base_rmse:.4f} (global mean = {global_mean:.3f})")
    print(f"  beats baseline: {'yes' if test_rmse < base_rmse else 'NO'}")

    if args.csv_out:
        row = f"serial,{len(ratings)},1,1,{seconds:.3f},{test_rmse:.4f},baseline_rmse={base_rmse:.4f}\n"
        with open(args.csv_out, "a", encoding="utf-8") as fh:
            fh.write(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
