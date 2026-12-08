#!/usr/bin/env python3
"""Draw docs/architecture.png from a fixed layout (no data needed)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = "#1b2430"
BLUE, BLUE_BG = "#1f4e79", "#dce9f5"
GREEN, GREEN_BG = "#2e6b45", "#e2f0e6"
AMBER, AMBER_BG = "#8a5a00", "#fbf0dc"
GREY, GREY_BG = "#5f6b7a", "#eef1f4"

fig, ax = plt.subplots(figsize=(14, 7.6))
ax.set_xlim(0, 100)
ax.set_ylim(18, 100)
ax.axis("off")


def box(x, y, w, h, title, lines, edge, face, body=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                linewidth=1.7, edgecolor=edge, facecolor=face))
    ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top",
            fontsize=13, fontweight="bold", color=edge)
    for k, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 8.8 - k * 4.6, line, ha="center", va="top",
                fontsize=body, color=INK)


def arrow(p1, p2, color=INK, style="-|>", lw=1.6, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=16,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle="arc3,rad=%s" % rad))


ax.text(50, 98, "CineScale - one model, two training paths", ha="center", va="top",
        fontsize=19, fontweight="bold", color=INK)
ax.text(50, 93.5, "SCx61 capstone: Spark ALS on the cluster vs the same ALS on one machine",
        ha="center", va="top", fontsize=11, color="#4a5568")

box(2, 68, 24, 22, "MovieLens data",
    ["data/download.sh", "100K / 1M / 10M", "data/sample/ offline"], BLUE, BLUE_BG)
box(34, 68, 34, 22, "Single machine path",
    ["src/serial/als_serial.py", "NumPy ALS, one process", "the correctness oracle"], GREEN, GREEN_BG)
box(78, 68, 20, 22, "Measured per run",
    ["training time (s)", "test RMSE", "master + parallelism"], AMBER, AMBER_BG, body=9.5)
box(34, 32, 34, 28, "Cluster path",
    ["docker compose: master + 2 workers", "src/distributed/als_spark.py",
     "Spark MLlib ALS", "partitions by user and item"], BLUE, BLUE_BG)
box(78, 32, 20, 28, "Artefacts",
    ["results.csv", "speedup.png", "slides.pdf", "FAILURE_LOG.md"], GREY, GREY_BG, body=10)

arrow((26.5, 79), (33.5, 79))
arrow((24, 68), (34, 60.5), rad=-0.12)
arrow((68.5, 79), (77.5, 79))
# cluster -> measured: elbow so the run never crosses the note in the middle
ax.plot([68.5, 74.5], [50, 50], color=INK, linewidth=1.6, solid_capstyle="butt")
arrow((74.5, 50), (74.5, 67.5))
arrow((88, 67.5), (88, 60.5))

arrow((42, 67.5), (42, 60.5), color=GREEN, style="<|-|>", lw=1.5, ls=(0, (4, 3)))
ax.text(44.5, 64, "same data, split, seed, hyper-parameters\ntests/test_correctness.py: |dRMSE| < 0.05",
        ha="left", va="center", fontsize=8.8, color=GREEN)

ax.text(50, 24, "Every number in the report comes from a run that finished.\nA cell with no run behind it stays <TBD>.",
        ha="center", va="center", fontsize=11, style="italic", color="#4a5568")

fig.savefig("docs/architecture.png", dpi=170, bbox_inches="tight", facecolor="white")
print("wrote docs/architecture.png")
