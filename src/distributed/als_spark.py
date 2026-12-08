#!/usr/bin/env python3
"""Spark ALS job for CineScale (the distributed half of the comparison).

Run against the Docker cluster:

    docker compose exec spark-master spark-submit \
        --master spark://spark-master:7077 \
        /opt/cinescale/src/distributed/als_spark.py \
        --ratings /opt/cinescale/data/sample/ratings.csv

or on a single machine, N threads:

    spark-submit --master local[4] src/distributed/als_spark.py \
        --ratings data/sample/ratings.csv

Prints the same fields as src/serial/als_serial.py so the two can be compared
directly, plus the Spark master and default parallelism actually used.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

MIN_RATING = 1.0
MAX_RATING = 5.0


def split(seed: int, test_frac: float):
    """Identical rule to src/serial/als_serial.py's split().

    Both paths must see the same train/test rows, so the permutation is derived
    from the same generator with the same seed. Kept as a plain function so the
    serial half stays readable without importing Spark.
    """
    def _split(n_rows: int):
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_rows)
        n_test = int(round(n_rows * test_frac))
        return set(int(i) for i in order[:n_test]), set(int(i) for i in order[n_test:])
    return _split


def main() -> int:
    ap = argparse.ArgumentParser(description="Spark ALS for CineScale")
    ap.add_argument("--ratings", default="data/sample/ratings.csv")
    ap.add_argument("--factors", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--reg", type=float, default=0.5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--partitions", type=int, default=0,
                    help="shuffle partitions; 0 leaves Spark's default")
    ap.add_argument("--csv-out", default=None, help="append one result row to this CSV")
    args = ap.parse_args()

    spark = SparkSession.builder.appName("CineScale-ALS").getOrCreate()
    if args.partitions:
        spark.conf.set("spark.sql.shuffle.partitions", str(args.partitions))
    sc = spark.sparkContext

    df = (spark.read.option("header", True).option("inferSchema", True)
          .csv(args.ratings)
          .select(F.col("userId").cast("int"), F.col("movieId").cast("int"),
                  F.col("rating").cast("float")))
    n_rows = df.count()

    # Same deterministic split as the serial baseline: rank the rows once, then
    # tag them. The serial script draws the permutation from the same seed over
    # the same row order (file order), so the two agree row for row.
    splitter = split(args.seed, args.test_frac)
    test_ids, train_ids = splitter(n_rows)
    bc_test = sc.broadcast(test_ids)

    indexed = df.withColumn("row_id", F.monotonically_increasing_id().cast("int"))
    # monotonically_increasing_id is not guaranteed contiguous; the serial script
    # ranks by file order, so re-rank explicitly to match it.
    window_spec = F.row_number().over(__import__("pyspark.sql.window", fromlist=["Window"]).Window.orderBy("row_id"))
    indexed = indexed.withColumn("row_id", window_spec - 1)
    is_test = F.udf(lambda r: r in bc_test.value, "boolean")
    indexed = indexed.withColumn("_is_test", is_test(F.col("row_id")))
    train_df = indexed.filter(~F.col("_is_test")).drop("_is_test", "row_id").cache()
    test_df = indexed.filter(F.col("_is_test")).drop("_is_test", "row_id").cache()

    als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
              rank=args.factors, maxIter=args.iterations, regParam=args.reg,
              coldStartStrategy="drop", nonnegative=False, seed=args.seed)

    # Centre on the training mean, exactly as the serial baseline does: the two
    # paths must fit the same target or their RMSEs are not comparable.
    global_mean = float(train_df.agg(F.mean("rating")).first()[0])
    train_fit = train_df.withColumn("rating", F.col("rating") - F.lit(global_mean))

    t0 = time.perf_counter()
    model = als.fit(train_fit)
    seconds = time.perf_counter() - t0

    preds = (model.transform(test_df)
             .withColumn("prediction", F.col("prediction") + F.lit(global_mean)))
    test_rmse = RegressionEvaluator(metricName="rmse", labelCol="rating",
                                    predictionCol="prediction").evaluate(preds)

    baseline = test_df.withColumn("prediction", F.lit(float(global_mean)))
    base_rmse = RegressionEvaluator(metricName="rmse", labelCol="rating",
                                    predictionCol="prediction").evaluate(baseline)

    print("CineScale distributed ALS (Spark)")
    print(f"  ratings file : {args.ratings}")
    print(f"  master       : {sc.master}")
    print(f"  parallelism  : {sc.defaultParallelism}")
    print(f"  shuffle parts: {spark.conf.get('spark.sql.shuffle.partitions')}")
    print(f"  ratings      : {n_rows} ({train_df.count()} train / {test_df.count()} test)")
    print(f"  factors      : {args.factors}")
    print(f"  iterations   : {args.iterations}")
    print(f"  reg          : {args.reg}")
    print(f"  seed         : {args.seed}")
    print(f"  train time   : {seconds:.3f} s")
    print(f"  test RMSE    : {test_rmse:.4f}")
    print(f"  baseline RMSE: {base_rmse:.4f} (global mean = {global_mean:.3f})")
    print(f"  beats baseline: {'yes' if test_rmse < base_rmse else 'NO'}")

    if args.csv_out:
        row = (f"spark,{n_rows},{sc.master},1,{seconds:.3f},{test_rmse:.4f},"
               f"baseline_rmse={base_rmse:.4f}\n")
        with open(args.csv_out, "a", encoding="utf-8") as fh:
            fh.write(row)

    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
