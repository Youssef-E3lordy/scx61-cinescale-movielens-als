#!/usr/bin/env python3
"""Draw docs/speedup.png from benchmarks/results.csv.

With no measured rows the chart is a labelled placeholder: it says so on the
image rather than drawing an invented curve.
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = Path("benchmarks/results.csv")
OUT = Path("docs/speedup.png")
INK = "#1b2430"


def load():
    if not CSV.exists():
        return []
    with CSV.open(newline="", encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh):
            try:
                rows.append({
                    "path": row["path"], "dataset": row["dataset"],
                    "master": row.get("master", ""),
                    "workers": int(row["workers"]), "run": int(row["run"]),
                    "seconds": float(row["seconds"]), "rmse": float(row["rmse"]),
                })
            except (KeyError, TypeError, ValueError):
                continue
        return rows


def main():
    rows = load()
    fig, ax = plt.subplots(figsize=(10, 6))
    if not rows:
        ax.set_xlabel("number of workers / threads")
        ax.set_ylabel("speed-up vs one worker")
        ax.set_xlim(0.5, 6.5)
        ax.set_ylim(0, 6.5)
        ax.grid(True, alpha=0.25)
        ax.plot([0.5, 6.5], [0.5, 6.5], linestyle="--", linewidth=1, color="#9aa5b1")
        ax.text(3.5, 3.6, "No measured data yet", ha="center", va="center",
                fontsize=22, color="#9aa5b1", fontweight="bold")
        ax.text(3.5, 3.05, "benchmarks/results.csv holds a header only.\nRun `make bench`, then `make charts`.",
                ha="center", va="center", fontsize=11, color="#4a5568")
        ax.set_title("CineScale - speed-up vs workers (placeholder)", fontsize=14, color=INK)
    else:
        by_ds = {}
        for r in rows:
            if r["path"] != "spark":
                continue
            by_ds.setdefault(r["dataset"], {}).setdefault(r["workers"], []).append(r["seconds"])
        for ds, per_w in sorted(by_ds.items()):
            base = min(per_w.get(1, [min(min(v) for v in per_w.values())]))[0] if per_w else None
            xs, ys = [], []
            for w in sorted(per_w):
                med = sorted(per_w[w])[len(per_w[w]) // 2]
                xs.append(w)
                ys.append(base / med if base else 1.0)
            ax.plot(xs, ys, marker="o", linewidth=2, label=ds)
        ax.set_xlabel("number of workers / threads")
        ax.set_ylabel("speed-up vs one worker")
        ax.grid(True, alpha=0.3)
        ax.legend(title="dataset")
        ax.set_title("CineScale - speed-up vs workers", fontsize=14, color=INK)
    OUT.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=170, facecolor="white")
    print("wrote %s (%d measured rows)" % (OUT, len(rows)))


if __name__ == "__main__":
    main()
