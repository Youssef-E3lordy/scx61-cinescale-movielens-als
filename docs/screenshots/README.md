# Screenshots and console captures

What belongs here, and why each one is evidence rather than decoration:

| File | Shows | Status |
|------|-------|--------|
| `serial_sample_run.txt` | Console output of the serial baseline on the committed sample: rows, factors, train time, RMSE, baseline RMSE | committed |
| `spark-cluster-up.png` | Spark master UI at `localhost:8080` listing the master and **two** alive workers | `<TBD: capture after make up>` |
| `distributed_sample_run.txt` | `spark-submit` output on the cluster, including `master` and `parallelism` | `<TBD>` |
| `test_correctness.png` | `make test` passing, both halves | `<TBD>` |
| `benchmark_run.png` | The benchmark harness mid-run, writing rows into `results.csv` | `<TBD>` |

Rule for every capture: it must show the command and the numbers in the same frame, so the number can be traced to the run that produced it.
