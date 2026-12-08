# CineScale — Distributed Movie Recommendation with ALS

**Pitch:** We train the same matrix-factorisation recommender twice — once on one machine and once on a Spark cluster — and measure the data size at which the cluster stops being optional.

SCx61 Distributed Computing capstone, Scientific Computing department, Faculty of Computers and Artificial Intelligence, Benha University.

**Status: checkpoint (Stage 0 + Stage 1).** Structure, serial baseline, cluster bring-up and the extension are in place. Every measured number below is a placeholder until the benchmark runs on the team cluster; nothing here is estimated.

## Contents

1. [Title and pitch](#1-title-and-pitch)
2. [Team](#2-team)
3. [Demo](#3-demo)
4. [The problem](#4-the-problem)
5. [Architecture](#5-architecture)
6. [Quick start](#6-quick-start)
7. [Results](#7-results)
8. [Correctness](#8-correctness)
9. [What broke and how we fixed it](#9-what-broke-and-how-we-fixed-it)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Tech stack with versions](#11-tech-stack-with-versions)
12. [Acknowledgements](#12-acknowledgements)

---

## 2. Team

Team **CineScale**, 5 members. Every member commits from their own GitHub account.

| # | Name | GitHub handle | Student ID | Role |
|---|------|---------------|------------|------|
| 1 | Youssef Elordy | [@Youssef-E3lordy](https://github.com/Youssef-E3lordy) | `<TBD: student ID>` | `<TBD: role>` |
| 2 | `<TBD: name>` | `<TBD: @handle>` | `<TBD: student ID>` | `<TBD: role>` |
| 3 | `<TBD: name>` | `<TBD: @handle>` | `<TBD: student ID>` | `<TBD: role>` |
| 4 | `<TBD: name>` | `<TBD: @handle>` | `<TBD: student ID>` | `<TBD: role>` |
| 5 | `<TBD: name>` | `<TBD: @handle>` | `<TBD: student ID>` | `<TBD: role>` |

Per-member work is recorded in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## 3. Demo

What the demo shows, in this order:

1. `make up` — the 3-node cluster starts (one master, two workers) and the Spark master UI lists both workers.
2. `make serial` — the single-process ALS baseline trains on the committed sample and prints its training time and RMSE.
3. `make distributed` — the same model trains with Spark ALS on the cluster and prints the same two numbers.
4. `make test` — the correctness test compares the two results.

Demo video (3-5 minutes): `<TBD: link — required in the README before the Mon 14/12 23:59 freeze>`.

Console captures live in [docs/screenshots/](docs/screenshots/).

## 4. The problem

Recommender systems get better as interaction data grows, and the training cost grows with it. Alternating Least Squares (ALS) is iterative: each iteration factorises the full user-item matrix, so a single machine's memory and core count cap the data size it can train on before the run becomes impractical.

Our capstone question is therefore a measurement, not an opinion: **on this cluster, at what data size does one machine stop being enough?**

### Our extension — assigned card (CineScale)

**Problem it solves:** At what data size does one machine stop being enough for recommendations?

**Course concept used:** Week 7 — Spark ALS (MLlib) and scaling an iterative model out across a cluster.

**What we build:** Train the same ALS model, with the same hyper-parameters and the same train/test split, on MovieLens 100K, 1M and 10M — once as a single-machine run, once on the cluster.

**Proof:** Training time against data size, plotted for one machine and for the cluster, plus the point where the cluster starts to win.

`<TBD: TA confirmation of this extension card — see the checklist before the Dec 12 clinic.>`

## 5. Architecture

![Architecture](docs/architecture.png)

Two training paths over the same data and the same model:

- **Serial path** (`src/serial/`) — one Python process, a NumPy ALS implementation. It is the oracle: same maths, no distribution, so it is the reference the cluster result is checked against.
- **Distributed path** (`src/distributed/`) — `spark-submit` against the Docker cluster: one master container plus two worker containers, built from one image. Spark partitions the ratings by user and by item, and MLlib's ALS does the alternating least-squares steps as Spark jobs.

Data flows: `data/download.sh` → `data/ml-*/ratings.csv` → both training paths → timing and RMSE → `benchmarks/results.csv` → `docs/speedup.png`.

The committed sample in `data/sample/` lets the whole demo run offline, without downloading 10M ratings first.

## 6. Quick start

Requirements: Docker with Compose v2, about 6 GB of free disk for the image plus the 10M dataset, and `make`.

```bash
make up            # build the image and start master + 2 workers
make sample        # check the committed offline sample is present
make serial        # single-process ALS baseline on the sample (prints time + RMSE)
make distributed   # Spark ALS on the cluster, same sample (prints time + RMSE)
make test          # correctness: serial vs distributed
make bench         # the full 100K / 1M / 10M benchmark into benchmarks/results.csv
make down          # stop the cluster
```

Full-size datasets are not committed. Fetch them once:

```bash
bash data/download.sh          # MovieLens 100K, 1M and 10M into data/
bash data/download.sh 100k     # or a single one
```

Spark master UI: <http://localhost:8080>. Application UI while a job runs: <http://localhost:4040>.

## 7. Results

**No measured numbers yet.** Every cell below is filled from `benchmarks/results.csv` after the benchmark runs on the team cluster. Placeholders are deliberate: a guessed number in this table is worse than an empty one.

### Training time against data size (the extension's proof)

| Dataset | Ratings | Single machine (s) | Cluster, 2 workers (s) | Cluster wins? |
|---------|---------|--------------------|------------------------|---------------|
| MovieLens 100K | 100,000 | `<TBD>` | `<TBD>` | `<TBD>` |
| MovieLens 1M | 1,000,209 | `<TBD>` | `<TBD>` | `<TBD>` |
| MovieLens 10M | 10,000,054 | `<TBD>` | `<TBD>` | `<TBD>` |

### Workers against time (1M, 3 runs each)

| Workers | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) | Speed-up vs 1 worker |
|---------|-----------|-----------|-----------|------------|----------------------|
| 1 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | 1.00 |
| 2 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| 4 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| 6 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |

![Speed-up](docs/speedup.png)

### What has actually been run

| Run | Where | Status |
|-----|-------|--------|
| Serial ALS on `data/sample/` | Authoring machine (Linux, no cluster) | **Ran** — console output in [docs/screenshots/serial_sample_run.txt](docs/screenshots/serial_sample_run.txt) |
| Correctness test, serial half | Authoring machine | **Ran** — `python3 -m unittest tests.test_correctness` |
| Spark ALS on the cluster | Team cluster | **Not run yet** — no Docker or PySpark in the authoring environment |
| Full 100K / 1M / 10M benchmark | Team cluster | **Not run yet** |

## 8. Correctness

`tests/test_correctness.py` checks the model, not just the plumbing:

- **Serial ALS, exact case** — a synthetic ratings matrix that is exactly rank-2 is factorised; the test asserts the recovered predictions match the input to within tolerance. This runs anywhere, with NumPy only.
- **Serial vs distributed** — the same sample, seed, factors, regularisation and split are trained by `src/serial/als_serial.py` and by Spark ALS; the test asserts the two test-set RMSEs agree within tolerance and that both beat a global-mean baseline. This half needs PySpark and is skipped with a clear message when it is unavailable, so the suite never reports a pass it did not earn.

```bash
make test                      # both halves, in the cluster image
python3 -m unittest tests.test_correctness   # serial half only, no cluster needed
```

## 9. What broke and how we fixed it

The running log is [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md). The course requires a real bug, found and fixed, with the evidence that found it. Entries are added as they happen, not reconstructed at the end; the log currently records what has been set up and which failure modes the benchmark is designed to expose.

## 10. Limitations and next steps

- The checkpoint trains on a small offline sample; the 100K / 1M / 10M comparison is the final stage.
- Two workers is not six: the worker sweep needs a larger machine or a different orchestration, and the plan is to record where the curve flattens rather than to force it.
- MovieLens ratings are explicit feedback; the implicit-feedback variant is out of scope.
- Single-machine baseline and cluster baseline must run on the same hardware class, otherwise the comparison measures the hardware, not the distribution. `<TBD: confirm the baseline machine spec>`
- No cache, no tuning of shuffle partitions yet; both would change absolute times and are held constant so the comparison stays fair.

## 11. Tech stack with versions

| Component | Version | Where |
|-----------|---------|-------|
| Python | 3.11 | image `python:3.11-slim` |
| PySpark / Spark MLlib | 3.5.3 | `requirements.txt` |
| Java (JRE) | 17 headless | Dockerfile |
| NumPy | >=1.26,<3 | `requirements.txt` |
| pandas | >=2.0 | `requirements.txt` |
| matplotlib | >=3.8 | charts |
| Docker Compose | v2 | `docker-compose.yml` |
| MovieLens | 100K / 1M / 10M | GroupLens |

`<TBD: pin the exact versions printed by \`pip freeze\` in the image once the cluster runs.>`

## 12. Acknowledgements

- MovieLens datasets by GroupLens Research, University of Minnesota — F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 2015.
- SCx61 teaching staff, Scientific Computing department, Benha University, for the lab scaffolding this cluster setup follows.
- Spark MLlib's ALS implementation, which is the distributed half of the comparison.
