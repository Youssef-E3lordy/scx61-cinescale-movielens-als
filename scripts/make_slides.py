#!/usr/bin/env python3
"""Build docs/slides.pdf - 10 slides, checkpoint draft.

Numbers that no run has produced yet stay visibly <TBD>; the deck is a
structure to fill, not a claim.
"""
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import landscape
from reportlab.pdfgen import canvas

W, H = 960, 540
INK = HexColor("#1b2430")
BLUE = HexColor("#1f4e79")
GREY = HexColor("#5a6673")

SLIDES = [
    ("CineScale - Distributed Movie Recommendation with ALS", [
        "SCx61 Distributed Computing capstone - Benha University, Scientific Computing",
        "Team: Youssef Elordy + <TBD: four teammates>",
        "Spark ALS on a cluster vs the same ALS on one machine",
        "Checkpoint draft - measured numbers marked <TBD> until the cluster runs",
    ]),
    ("The problem", [
        "Recommenders get better as interaction data grows",
        "ALS is iterative: every iteration factorises the whole user-item matrix",
        "One machine's memory and cores cap the data size it can train on",
        "So the question is a measurement, not an opinion",
    ]),
    ("Our question (assigned extension)", [
        "At what data size does one machine stop being enough for recommendations?",
        "Course concept: Week 7 - Spark ALS, scaling an iterative model out",
        "Build: same model on MovieLens 100K, 1M and 10M",
        "Proof: training time vs data size for one machine and for the cluster, and the crossover",
    ]),
    ("Approach: one model, two paths", [
        "Serial path - NumPy ALS in one process: the oracle",
        "Distributed path - Spark MLlib ALS on a 3-node Docker cluster",
        "Identical data, split, seed, factors and regularisation on both sides",
        "If the two disagree, the comparison is meaningless - so correctness comes first",
    ]),
    ("Architecture", [
        "docker compose: one master, two workers, one image",
        "Data -> both paths -> timing and RMSE -> results.csv -> speed-up chart",
        "See docs/architecture.png",
        "Master UI on :8080, application UI on :4040",
    ]),
    ("Data and protocol", [
        "MovieLens 100K / 1M / 10M from GroupLens, fetched by data/download.sh",
        "Offline sample committed so the demo and tests run with no network",
        "Fixed 80/20 split from one seed, identical in both paths",
        "Three runs per configuration, median reported, timing around fit() only",
    ]),
    ("Correctness first", [
        "Serial ALS recovers an exactly rank-2 matrix within tolerance",
        "Serial vs Spark test RMSE must agree within 0.05",
        "Both must beat a global-mean baseline",
        "Serial on the committed sample: RMSE 1.038 vs baseline 1.129 (measured)",
    ]),
    ("Results: time against data size", [
        "100K: single machine <TBD> s - cluster <TBD> s",
        "1M: single machine <TBD> s - cluster <TBD> s",
        "10M: single machine <TBD> s - cluster <TBD> s",
        "Crossover point: <TBD> - this is the extension's answer",
    ]),
    ("Results: speed-up against workers", [
        "1 / 2 / 4 / 6 workers, three runs each, median",
        "Speed-up vs one worker: <TBD>",
        "Where the curve flattens is the honest limit of this cluster",
        "Chart: docs/speedup.png",
    ]),
    ("What broke, and what is next", [
        "Logged in docs/FAILURE_LOG.md as it happens, with the evidence",
        "Example: the baseline first scored worse than predicting the average - overfit on a too-sparse sample, fixed by using the full 100K set",
        "Next: cluster runs, worker sweep, the crossover number",
        "Then: demo video, final repo tag v1.0",
    ]),
]


def slide(c, n, title, bullets):
    c.setFillColor(HexColor("#ffffff"))
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(BLUE)
    c.rect(0, H - 8, W, 8, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 30 if len(title) < 48 else 25)
    c.drawString(56, H - 84, title)
    c.setStrokeColor(HexColor("#c9d3dd"))
    c.setLineWidth(1)
    c.line(56, H - 100, W - 56, H - 100)
    c.setFillColor(INK)
    y = H - 165
    for b in bullets:
        c.setFillColor(BLUE)
        c.circle(62, y + 5, 3.2, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont("Helvetica", 20)
        for k, line in enumerate(_wrap(b, 78)):
            c.drawString(80, y, line)
            y -= 30
        y -= 20
    c.setFillColor(GREY)
    c.setFont("Helvetica", 10)
    c.drawString(56, 26, "CineScale - SCx61 capstone - checkpoint draft - %d/10" % n)


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def main():
    out = Path("docs/slides.pdf")
    c = canvas.Canvas(str(out), pagesize=landscape((W, H)))
    for n, (title, bullets) in enumerate(SLIDES, start=1):
        slide(c, n, title, bullets)
        c.showPage()
    c.save()
    print("wrote %s (%d slides)" % (out, len(SLIDES)))


if __name__ == "__main__":
    main()
