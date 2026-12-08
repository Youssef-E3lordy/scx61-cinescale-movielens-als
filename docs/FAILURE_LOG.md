# FAILURE_LOG

One entry per real failure, written when it happened: what we saw, how we found it, what we changed, and the evidence that the fix held. Entries are not reconstructed at the end.

Format per entry:

```
## <date> — <one line: what broke>
- Where: <component, container, command>
- Symptom: <the exact error or the wrong number we saw>
- How we found it: <log line, UI panel, comparison that exposed it>
- Root cause: <why it happened>
- Fix: <the change, with commit sha>
- Evidence it held: <re-run output, before/after numbers>
```

## Entries

## 2026-12-08 - the serial baseline scored worse than predicting the average

- Where: `src/serial/als_serial.py`, first run on a 250-user slice of MovieLens 100K.
- Symptom: test RMSE **1.4291** against a global-mean baseline of **1.1730**. A recommender that loses to "predict 3.5 for everything" is not a baseline, it is a bug.
- How we found it: `tests/test_correctness.py::TestSerialBeatsBaseline` asserted the model must beat the baseline by at least 0.02 and failed on the first run.
- Root cause: the slice was too sparse on the item side, about 17 ratings per film, while the model had 20 factors and `reg=0.1`. Training RMSE was 0.22 and the prediction spread (std 1.47) was wider than the ratings themselves (std 1.17): the factors memorised the training rows. Correlation with the held-out ratings was only 0.21.
- Fix: use the full MovieLens 100K ratings as the committed offline sample (2.1 MB, still inside the 5 MB limit) and set the defaults to `factors=10, reg=0.5, iterations=15`. See `data/sample/README.md`.
- Evidence it held: same test, same seed, after the change: test RMSE **1.038** against a baseline of **1.129**, and the assertion passes. Console output is in `docs/screenshots/serial_sample_run.txt`.

## Failure modes the harness is set up to catch

Not failures yet: the list of what we expect to go wrong, so the first runs look for it deliberately.

| Suspected failure | How it would show up | Where we would look |
|-------------------|----------------------|---------------------|
| Worker never joins the cluster | `spark-submit` runs but `defaultParallelism` stays at 1, times barely move | Spark master UI on `:8080` shows one worker; job output prints `parallelism` |
| Serial and Spark disagree on the split | Test RMSEs differ by more than 0.05 on identical hyper-parameters | `tests/test_correctness.py`, both halves |
| Cold-start users inflate the error | Spark RMSE far worse than serial with the same data | `coldStartStrategy="drop"` in `als_spark.py`; count of dropped predictions |
| Driver memory exhaustion on 10M | `OutOfMemoryError` in the master container | `docker compose logs spark-master` |
| Shuffle partitions left at the default | Long tail of small tasks, cluster underused on small data | `spark.sql.shuffle.partitions` printed by the job |
| Timing measured over the wrong window | Numbers not reproducible across runs | `train time` is timed around `als.fit()` only, never around data loading |
