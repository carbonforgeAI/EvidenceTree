"""Measure Figure 1's rendered text boxes and report collisions.

Runs ``make_pipeline.py`` up to its save step, then checks every text artist
against every other text artist (overlap) and against the panel and top-row box
edges it is supposed to sit inside (overflow).  Exit status 1 on any finding.
Pairs that are meant to touch (a sub-block label on the same line as its first
transcript line) are reported only if they actually overlap in x.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

SRC = Path(__file__).resolve().parent / "make_pipeline.py"
code = SRC.read_text(encoding="utf-8").split('output = HERE / "generated"')[0]
ns: dict = {"__file__": str(SRC), "__name__": "figure_under_test"}
exec(compile(code, str(SRC), "exec"), ns)
fig = ns["fig"]
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

texts = [t for ax in fig.axes for t in ax.texts if t.get_text().strip()]
for ax in fig.axes:
    if not ax.axison:
        continue
    texts.extend(
        lab for lab in ax.get_xticklabels() + ax.get_yticklabels() if lab.get_text()
    )
    texts.extend([ax.xaxis.label, ax.yaxis.label])
texts = [t for t in texts if t.get_text().strip()]
boxes = [p for p in ns["ax"].patches if isinstance(p, FancyBboxPatch)]
arrows = [p for p in ns["ax"].patches if isinstance(p, FancyArrowPatch)]

PT = fig.dpi / 72.0


def bb(artist):
    return artist.get_window_extent(renderer)


def overlap(a, b):
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)), max(
        0.0, min(a.y1, b.y1) - max(a.y0, b.y0)
    )


findings: list[str] = []
tb = [(t, bb(t)) for t in texts]
for i, (t1, b1) in enumerate(tb):
    for t2, b2 in tb[i + 1 :]:
        ox, oy = overlap(b1, b2)
        if ox > 0.6 * PT and oy > 0.6 * PT:
            overlap_size = f"{ox / PT:.1f}x{oy / PT:.1f}pt"
            findings.append(
                f"TEXT/TEXT {overlap_size}: {t1.get_text()!r} <-> {t2.get_text()!r}"
            )

# a text whose centre lies inside a box must stay inside that box's edges
for t, b in tb:
    cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    for p in boxes:
        pb = bb(p)
        if p.get_facecolor()[3] == 0 or p.get_linewidth() == 0:
            continue
        if pb.x0 < cx < pb.x1 and pb.y0 < cy < pb.y1:
            pad = 1.0 * PT
            if (
                b.x0 < pb.x0 + pad
                or b.x1 > pb.x1 - pad
                or b.y0 < pb.y0 + pad
                or b.y1 > pb.y1 - pad
            ):
                bounds = (
                    f"({pb.x0 / PT:.0f},{pb.y0 / PT:.0f})-"
                    f"({pb.x1 / PT:.0f},{pb.y1 / PT:.0f})pt"
                )
                horizontal = (
                    f"L{max(0, pb.x0 + pad - b.x0) / PT:.1f} "
                    f"R{max(0, b.x1 - pb.x1 + pad) / PT:.1f}"
                )
                vertical = (
                    f"B{max(0, pb.y0 + pad - b.y0) / PT:.1f} "
                    f"T{max(0, b.y1 - pb.y1 + pad) / PT:.1f}"
                )
                findings.append(
                    f"TEXT/BOX-EDGE: {t.get_text()!r} exceeds box at "
                    f"{bounds} by {horizontal} {vertical}"
                )
            break  # innermost-first is not guaranteed, but boxes nest rarely here

# Labels may sit beside a handoff arrow, but no arrow shaft or head may pass
# through rendered text.  This catches the narrow-band failures that motivated
# the generous gaps between the three lanes.
for t, b in tb:
    for a in arrows:
        ox, oy = overlap(b, bb(a))
        if ox > 0.4 * PT and oy > 0.4 * PT:
            findings.append(f"TEXT/ARROW {ox / PT:.1f}x{oy / PT:.1f}pt: {t.get_text()!r}")

# a box edge that passes through a text bbox strikes the text, wherever its centre lies
for t, b in tb:
    for p in boxes:
        if p.get_facecolor()[3] == 0 or p.get_linewidth() == 0:
            continue
        pb = bb(p)
        for ey in (pb.y0, pb.y1):
            if b.y0 < ey < b.y1 and max(b.x0, pb.x0) < min(b.x1, pb.x1):
                findings.append(
                    f"TEXT/EDGE-CROSS: {t.get_text()!r} crossed by a box edge "
                    f"at y={ey / PT:.0f}pt"
                )
        for ex in (pb.x0, pb.x1):
            if b.x0 < ex < b.x1 and max(b.y0, pb.y0) < min(b.y1, pb.y1):
                findings.append(
                    f"TEXT/EDGE-CROSS: {t.get_text()!r} crossed by a box edge "
                    f"at x={ex / PT:.0f}pt"
                )

W, H = fig.get_size_inches()
for t, b in tb:
    if b.x0 < 0 or b.y0 < 0 or b.x1 > W * fig.dpi or b.y1 > H * fig.dpi:
        findings.append(f"TEXT/FIGURE-EDGE: {t.get_text()!r}")

sizes = sorted({round(t.get_fontsize(), 2) for t in texts})
print(f"{len(texts)} text artists; font sizes used: {sizes}")
small = [t.get_text() for t in texts if t.get_fontsize() < 5.5]
if small:
    findings.append(f"FONT<5.5pt: {small}")
for f in findings:
    print(f)
print("OK: no collisions" if not findings else f"{len(findings)} finding(s)")
plt.close(fig)
sys.exit(1 if findings else 0)
