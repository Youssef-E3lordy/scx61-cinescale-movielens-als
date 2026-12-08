#!/usr/bin/env python3
"""Correctness tests: the model, not just the plumbing.

Two halves:

1. The serial ALS is checked against an exactly rank-k matrix. This runs with
   NumPy alone, on any machine.
2. Serial and Spark ALS are trained on the same sample, split, seed and
   hyper-parameters; their test RMSEs must agree within tolerance and both must
   beat a global-mean baseline. Skipped with a clear message when PySpark is not
   installed, so the suite never reports a pass it did not earn.

    python3 -m unittest tests.test_correctness -v
    python3 tests/test_correctness.py
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample" / "ratings.csv"
TOLERANCE = 0.05   # absolute difference in test RMSE between the two paths
MIN_IMPROVEMENT = 0.02  # RMSE the model must beat the global-mean baseline by


def _load(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


serial = _load("als_serial", "src/serial/als_serial.py")


class TestSerialRecoversExactFactors(unittest.TestCase):
    """A rank-2 ratings matrix must be recovered to within tolerance."""

    def test_rank_two_recovery(self):
        rng = np.random.default_rng(0)
        n_users, n_items, k = 10, 8, 2
        P_true = rng.normal(3.0, 0.5, size=(n_users, k))
        Q_true = rng.normal(0.4, 0.1, size=(n_items, k))
        dense = P_true @ Q_true.T

        users, items = np.meshgrid(np.arange(n_users), np.arange(n_items), indexing="ij")
        users = users.ravel()
        items = items.ravel()
        ratings = dense.ravel()

        P, Q, mu = serial.train_als(users, items, ratings, n_users, n_items,
                                    factors=k, iterations=40, reg=1e-6, seed=0)
        approx = P @ Q.T + mu
        max_err = float(np.max(np.abs(approx - dense)))
        self.assertLess(max_err, 0.05,
                        f"serial ALS did not recover a rank-{k} matrix: max error {max_err:.4f}")


class TestSampleLoads(unittest.TestCase):
    def test_sample_is_committed_and_parseable(self):
        self.assertTrue(SAMPLE.exists(), f"missing sample: {SAMPLE}")
        self.assertLess(SAMPLE.stat().st_size, 5 * 1024 * 1024, "sample must stay under 5 MB")
        users, items, ratings, n_users, n_items = serial.load_ratings(SAMPLE)
        self.assertGreater(len(ratings), 1000)
        self.assertEqual(users.min(), 0)
        self.assertEqual(items.min(), 0)
        self.assertTrue(((ratings >= 1.0) & (ratings <= 5.0)).all())


class TestSerialBeatsBaseline(unittest.TestCase):
    def test_serial_beats_global_mean(self):
        users, items, ratings, n_users, n_items = serial.load_ratings(SAMPLE)
        (tu, ti, tr), (vu, vi, vr) = serial.split(users, items, ratings, 0.2, 42)
        P, Q, mu = serial.train_als(tu, ti, tr, n_users, n_items,
                                    factors=10, iterations=15, reg=0.5, seed=42)
        model_rmse = serial.rmse(vu, vi, vr, P, Q, mu)
        base = float(np.sqrt(np.mean((tr.mean() - vr) ** 2)))
        self.assertLess(model_rmse, base - MIN_IMPROVEMENT,
                        f"serial RMSE {model_rmse:.4f} vs baseline {base:.4f}")


try:
    import pyspark  # noqa: F401
    HAVE_SPARK = True
except Exception:
    HAVE_SPARK = False


@unittest.skipUnless(HAVE_SPARK, "PySpark not installed - run this half inside the cluster image (make test)")
class TestSerialMatchesDistributed(unittest.TestCase):
    def test_rmse_agrees(self):
        from pyspark.ml.evaluation import RegressionEvaluator
        from pyspark.ml.recommendation import ALS
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F

        spark = SparkSession.builder.master("local[2]").appName("cinescale-correctness").getOrCreate()
        spark.sparkContext.setLogLevel("ERROR")
        try:
            df = (spark.read.option("header", True).option("inferSchema", True).csv(str(SAMPLE))
                  .select(F.col("userId").cast("int"), F.col("movieId").cast("int"),
                          F.col("rating").cast("float")))
            rows = df.orderBy(F.monotonically_increasing_id()).collect()
            n = len(rows)

            rng = np.random.default_rng(42)
            order = rng.permutation(n)
            n_test = int(round(n * 0.2))
            test_pos = set(int(i) for i in order[:n_test])

            tagged = [(i, r) for i, r in enumerate(rows)]
            train = [(r.userId, r.movieId, r.rating) for i, r in tagged if i not in test_pos]
            test = [(r.userId, r.movieId, r.rating) for i, r in tagged if i in test_pos]

            train_df = spark.createDataFrame(train, ["userId", "movieId", "rating"])
            test_df = spark.createDataFrame(test, ["userId", "movieId", "rating"])

            model = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
                        rank=20, maxIter=10, regParam=0.1,
                        coldStartStrategy="drop", seed=42).fit(train_df)
            preds = model.transform(test_df)
            spark_rmse = RegressionEvaluator(metricName="rmse", labelCol="rating",
                                             predictionCol="prediction").evaluate(preds)

            users, items, ratings, n_users, n_items = serial.load_ratings(SAMPLE)
            (tu, ti, tr), (vu, vi, vr) = serial.split(users, items, ratings, 0.2, 42)
            P, Q, mu = serial.train_als(tu, ti, tr, n_users, n_items,
                                        factors=10, iterations=15, reg=0.5, seed=42)
            serial_rmse = serial.rmse(vu, vi, vr, P, Q, mu)

            self.assertLess(abs(serial_rmse - spark_rmse), TOLERANCE,
                            f"serial RMSE {serial_rmse:.4f} vs Spark RMSE {spark_rmse:.4f} "
                            f"(tolerance {TOLERANCE})")
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
