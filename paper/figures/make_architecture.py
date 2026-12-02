"""Architecture overview: LLM, MCP tools, EvidenceTree service, provider, resource.

Three columns follow the release order (compile -> activate -> collect); each
column aligns the MCP tool the LLM calls, the service step it triggers, and the
provider method that step invokes. Every label sits on the arrow it describes:
solid arrows are calls, dashed arrows are returns. Names are the real tool,
method, and type names of the code base.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "generated"
GREEN, BLUE, GRAY, ORANGE, VERMIL = "#009E73", "#0072B2", "#5F5F5F", "#D08A00", "#D55E00"
INK = "#222222"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 7, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

W, H = 100.0, 84.0
fig = plt.figure(figsize=(6.0, 6.0 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

LBL = dict(boxstyle="round,pad=0.3,rounding_size=0.3", fc="white", ec="none")


def lane(y0, y1, color, title, sub=None, tint="#FFFFFF"):
    ax.add_patch(FancyBboxPatch((2, y0), W - 4, y1 - y0, boxstyle="round,pad=0,rounding_size=1",
                                fc=tint, ec=color, lw=1.0, zorder=0))
    ax.text(4, y1 - 1.4, title, fontsize=8.5, fontweight="bold", color=color, va="top", zorder=3)
    if sub:
        ax.text(4, y1 - 4.9, sub, fontsize=6.6, color=INK, va="top", style="italic", zorder=3)


def step_box(x, y, w, h, title, detail, color, *, fs_title=7.4, fs_detail=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=color, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="center", fontsize=fs_title,
            fontweight="bold", color=color, zorder=3)
    ax.text(x + w / 2, y + 3.6, detail, ha="center", va="center", fontsize=fs_detail,
            color=INK, family="monospace", zorder=3, linespacing=1.35)


def arrow(p, q, color, *, ls="-", lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color,
                                 lw=lw, ls=ls, zorder=4, shrinkA=0, shrinkB=0))


def on_arrow(x, y, text, color, *, mono=True, fs=6.3):
    """Label centred on the arrow line at (x, y); the line passes through the box."""
    ax.text(x, y, text, fontsize=fs, color=color, ha="center", va="center",
            family="monospace" if mono else "serif", zorder=6, bbox=LBL, linespacing=1.25)


def boundary(y, text, color, key=None):
    ax.plot([2, W - 2], [y, y], color=color, lw=0.6, ls=":", zorder=1)
    ax.text(W - 6, y, text, fontsize=6.3, color=color, ha="right", va="center",
            fontweight="bold", bbox=LBL, zorder=6)
    if key:
        ax.text(4, y, key, fontsize=6.0, color=color, ha="left", va="center",
                style="italic", bbox=LBL, zorder=6)


# ------------------------------------------------------------------ lanes
Y_LLM = (73.5, 83.0)
Y_SVC = (33.0, 56.5)
Y_PRV = (6.5, 19.5)
Y_RES = (0.5, 4.5)
lane(*Y_LLM, GREEN, "LLM investigator",
     "explores with its own tools and picks a Claim; sees no credentials and no outcomes",
     tint="#F0FAF6")
lane(*Y_SVC, BLUE, "EvidenceTree service",
     "compiles the test, enforces the release order, keeps the ledger", tint="#EEF5FC")
lane(*Y_PRV, GRAY, "Provider adapter (ConfirmationProvider)",
     "trusted, host-side, owns the resource", tint="#F4F4F4")
lane(*Y_RES, ORANGE, "", tint="#FFF8EA")
ax.text(4, 2.5, "Resource (sealed)", fontsize=7.6, fontweight="bold", color=ORANGE, va="center")

boundary(65.5, "MCP tool boundary: typed tools are all the LLM can call", GREEN,
         key="solid arrow: call   dashed arrow: return")
boundary(25.5, "host-side provider interface: not in the LLM tool list", GRAY)

# ------------------------------------------------------------------ service steps
cols = [17.0, 43.0, 69.0]
OFF = 6.0
cw, by0, bh = 24.0, 38.0, 12.0
step_box(cols[0] - cw / 2, by0, cw, bh, "1  compile",
         "Claim + ConfirmationPlan →\nVerificationIR, EProcessIR", BLUE)
step_box(cols[1] - cw / 2, by0, cw, bh, "2  activate",
         "claim index $i$, level $\\alpha_i$\nthreshold $-\\log\\alpha_i$", BLUE)
step_box(cols[2] - cw / 2, by0, cw, bh, "3  collect",
         "accumulate $\\log E$\nsupported if $\\log E \\geq -\\log\\alpha_i$", BLUE)
LX0, LX1 = 83.0, 96.5
step_box(LX0, by0, LX1 - LX0, bh, "ledger", "events.jsonl\nappend-only", BLUE)
ymid = by0 + bh / 2
arrow((cols[0] + cw / 2, ymid), (cols[1] - cw / 2, ymid), BLUE, lw=0.7)
arrow((cols[1] + cw / 2, ymid), (cols[2] - cw / 2, ymid), BLUE, lw=0.7)
arrow((cols[2] + cw / 2, ymid), (LX0, ymid), BLUE, lw=0.7)
ax.text(50, 35.4,
        "order enforced: 1 → 2 → 3.   Inconclusive evidence stays in $\\log E$; "
        "a replication reuses $i$, $\\alpha_i$, and $\\log E$.",
        fontsize=6.3, color=BLUE, ha="center", va="center", style="italic")

# ------------------------------------------------------------------ LLM <-> service (MCP)
Y_CALL, Y_RET = 70.3, 60.6
calls = ["request_verification\n(Claim)", "activate_verification\n(id)", "collect_verification\n(id)"]
rets = ["verification_id,\ndiagnostics", "status", "$\\log E$ and status,\nnothing else"]
for c, call, ret in zip(cols, calls, rets):
    arrow((c - OFF, Y_LLM[0]), (c - OFF, by0 + bh), GREEN)
    arrow((c + OFF, by0 + bh), (c + OFF, Y_LLM[0]), GREEN, ls="--")
    on_arrow(c - OFF, Y_CALL, call, GREEN)
    on_arrow(c + OFF, Y_RET, ret, GREEN)
VX = (LX0 + LX1) / 2
arrow((VX - 4, Y_LLM[0]), (VX - 4, by0 + bh), GREEN)
arrow((VX + 4, by0 + bh), (VX + 4, Y_LLM[0]), GREEN, ls="--")
on_arrow(VX - 4, Y_CALL, "verify_ledger()", GREEN)
on_arrow(VX + 4, Y_RET, "replay\nreport", GREEN)

# ------------------------------------------------------------------ service <-> provider
Y_DOWN, Y_UP = 30.0, 22.2
c = cols[0]
arrow((c - OFF, by0), (c - OFF, Y_PRV[1]), GRAY)
arrow((c + OFF, Y_PRV[1]), (c + OFF, by0), GRAY, ls="--")
on_arrow(c - OFF, Y_DOWN, "prepare(Claim)\nreserve(binding)", GRAY)
on_arrow(c + OFF, Y_UP, "ConfirmationPlan:\nMeasurementContract,\nVerificationProtocol", GRAY, fs=5.9)
ax.text(cols[1], Y_DOWN, "no provider call:\nledger only", fontsize=6.0, color=GRAY,
        ha="center", va="center", style="italic", linespacing=1.25)
c = cols[2]
arrow((c - OFF, by0), (c - OFF, Y_PRV[1]), GRAY)
arrow((c + OFF, Y_PRV[1]), (c + OFF, by0), GRAY, ls="--")
on_arrow(c - OFF, Y_DOWN, "stream(binding)", GRAY)
on_arrow(c + OFF, Y_UP, "ConfirmationObservation\n(position, id, value)", GRAY, fs=5.9)

# ------------------------------------------------------------------ provider content
ax.add_patch(FancyBboxPatch((6, 7.6), 88, 4.8, boxstyle="round,pad=0,rounding_size=0.8",
                            fc="white", ec=GRAY, lw=0.8, zorder=2))
ax.text(50, 11.1, "declares before any outcome:  observation model · bounds · "
        "experimental unit · allocation · information boundary · cap",
        fontsize=6.1, color=INK, ha="center", va="center", zorder=3)
ax.text(50, 8.9, "assumes  $\\mathbb{E}[X_n \\mid \\mathcal{G}_{n-1}] \\leq m$  under the null; "
        "the compiler records this assumption but cannot check it",
        fontsize=6.1, color=INK, ha="center", va="center", zorder=3)

# ------------------------------------------------------------------ provider -> resource
arrow((cols[2] - OFF, Y_PRV[0]), (cols[2] - OFF, Y_RES[1]), ORANGE)
ax.text(cols[2] - OFF + 1.5, 5.5, "opened only inside stream()", fontsize=6.0, color=ORANGE,
        ha="left", va="center", family="monospace")
for x, t in ((36, "held-out rows"), (58, "simulator / lab batch"), (82, "fresh training runs")):
    ax.add_patch(FancyBboxPatch((x - 9, 1.2), 18, 2.6, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=ORANGE, lw=0.8, zorder=2))
    ax.text(x, 2.5, t, ha="center", va="center", fontsize=6.4, color=INK, zorder=3)

# ------------------------------------------------------------------ no LLM path
ax.plot([98.3, 98.3], [Y_LLM[0], Y_RES[1]], color=VERMIL, lw=0.8, ls=(0, (2, 2)), zorder=5)
ax.text(99.3, 40, "no path from the LLM to the provider or the resource", fontsize=6.0,
        color=VERMIL, rotation=90, ha="center", va="center")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "architecture.pdf")
fig.savefig(OUT / "architecture.png", dpi=220)
print("wrote", OUT / "architecture.pdf")
