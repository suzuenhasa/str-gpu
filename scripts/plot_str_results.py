#!/usr/bin/env python3
"""Render publication-grade 3-panel dark-mode benchmark figure for str-gpu."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/suzunik/str-gpu")

BG = "#0D1117"; PANEL = "#161B22"; GRID = "#262C36"; TEXT = "#E6EDF3"; MUTED = "#8B949E"
CYAN = "#00E5FF"; TEAL = "#38BDF8"; GREEN = "#3FB950"; AMBER = "#F59E0B"; PURPLE = "#A78BFA"; RED = "#F85149"; SLATE = "#64748B"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "text.color": TEXT, "font.family": "DejaVu Sans", "font.size": 10,
})

fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.05, 1.1]})
fig.patch.set_facecolor(BG)

# PANEL A: 50,000-Locus 30x Genome-Wide Runtime (Log Scale)
ax = axes[0]
labels = ["str-gpu\n(GPU Kernel)", "str-gpu\n(GPU + PCIe)", "C++ -O3\n(8 CPU Threads)", "C++ -O3\n(1 CPU Thread)"]
times = [0.4406, 0.5418, 70.7, 407.2]
cols = [CYAN, TEAL, AMBER, SLATE]
bars = ax.bar(np.arange(4), times, color=cols, width=0.58, zorder=3)
ax.set_yscale("log")
ax.set_ylim(0.2, 1600)
for i, (b, t) in enumerate(zip(bars, times)):
    txt = f"{t*1000:.0f} ms" if t < 1 else f"{t:.1f} s\n({t/60:.1f} min)"
    ax.text(b.get_x() + b.get_width()/2, t * 1.25, txt, ha="center", va="bottom",
            fontsize=9.1, fontweight="bold", color=cols[i] if i < 2 else TEXT)

ax.annotate("160.4× faster vs 8T C++\n924.3× faster vs 1T C++\n113,493 loci/s • 100% Parity",
            xy=(0, 0.9), xytext=(-0.35, 220),
            fontsize=8.6, fontweight="bold", color=GREEN,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0B2E1B", edgecolor=GREEN, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4, connectionstyle="arc3,rad=-0.15"))

ax.set_title("A. 50,000 Genome-Wide STRs @ 30× (2.22M Reads)", fontsize=11.6, fontweight="bold", pad=12)
ax.set_ylabel("Wall Time in Seconds (Log Scale — Lower is Better)", fontsize=10, fontweight="bold")
ax.set_xticks(np.arange(4))
ax.set_xticklabels(labels, fontsize=9)
ax.grid(axis="y", which="both", color=GRID, linestyle="--", linewidth=0.6, zorder=0)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# PANEL B: Accuracy & Recall Breakdown
ax = axes[1]
metrics = ["GPU vs CPU\nExact Parity", "Clinical Normal\nAlleles (EH Cat.)", "50k Genome-Wide\nNormal Alleles", "Pathogenic >150bp\nExpansion Recall"]
vals = [100.0, 100.0, 93.38, 96.09]
c2 = [GREEN, CYAN, TEAL, PURPLE]
bars2 = ax.bar(np.arange(4), vals, color=c2, width=0.56, zorder=3)
for b, v, c in zip(bars2, vals, c2):
    ax.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color=c)
ax.set_ylim(0, 114)
ax.set_title("B. Diploid Accuracy & Pathogenic Expansion Recall", fontsize=11.6, fontweight="bold", pad=12)
ax.set_ylabel("Accuracy / Recall (%)", fontsize=10, fontweight="bold")
ax.set_xticks(np.arange(4))
ax.set_xticklabels(metrics, fontsize=8.8)
ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, zorder=0)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# PANEL C: ExpansionHunter Clinical Catalog Ground-Truth vs GPU Calls (including >150bp IRR expansions!)
ax = axes[2]
clin_pts = [
    ("AR (GCA)",       19,  19, 19,  19, CYAN),
    ("ATXN2 (GCT)",    11,  11, 11,  11, CYAN),
    ("ATXN3 (GCT)",    26,  26, 26,  26, CYAN),
    ("ATXN7 (GCA)",    26,  26, 26,  26, CYAN),
    ("ATN1 (CAG)",     30,  30, 30,  30, CYAN),
    ("ATXN1 (TGC)",    77,  70, 56,  92, RED),
    ("AFF2 (GCC)",     79,  76, 60, 101, RED),
    ("ATXN8OS (CTA)", 103, 110, 85, 142, RED),
]
ax.plot([0, 125], [0, 125], color=MUTED, ls="--", lw=1.1, label="y = x (Exact Truth)", zorder=1)
ax.axvline(50, color=AMBER, ls=":", lw=1.1, alpha=0.85)
ax.text(52, 12, "Read Length Limit\n(~50 trinuc copies = 150 bp)\n→ IRR Poisson Regime", fontsize=8.0, color=AMBER)

offsets = [(6, -12), (6, -3), (6, 4), (-78, 6), (6, -10), (-82, 10), (8, -14), (-92, 8)]
for (name, tru, est, lo, hi, col), (dx, dy) in zip(clin_pts, offsets):
    yerr = [[max(0, est - lo)], [max(0, hi - est)]]
    ax.errorbar([tru], [est], yerr=yerr, fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3.5, markersize=7, zorder=4)
    if name in ("ATXN2 (GCT)", "ATN1 (CAG)", "ATXN1 (TGC)", "AFF2 (GCC)", "ATXN8OS (CTA)"):
        ax.annotate(name, (tru, est), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.2, fontweight="bold" if col == RED else "normal", color=col)

ax.scatter([], [], s=50, c=CYAN, label="Spanning / Flanking Regime (≤150 bp)")
ax.scatter([], [], s=50, c=RED, label="Pathogenic Expansion (>150 bp, IRR + 95% CI)")
ax.set_xlim(0, 120); ax.set_ylim(0, 150)
ax.set_title("C. Clinical Repeat Catalog: Truth vs GPU MLE (95% CI)", fontsize=11.6, fontweight="bold", pad=12)
ax.set_xlabel("True Longer Allele Repeat Copies", fontsize=10, fontweight="bold")
ax.set_ylabel("str-gpu MLE Copy Number (±95% CI)", fontsize=10, fontweight="bold")
ax.grid(True, color=GRID, linestyle="--", linewidth=0.6, zorder=0)
ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.1)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

fig.suptitle(
    "str-gpu: Zero-Dependency CUDA Clinical Repeat-Expansion & Genome-Wide STR Genotyper\n"
    "50,000 Loci @ 30× (652M Diploid Genotypes) in 0.44 s on RTX 2070  •  160× vs 8T CPU  •  100% GPU-CPU Parity",
    fontsize=13.2, fontweight="bold", y=0.99, color=TEXT
)
plt.tight_layout(rect=[0, 0, 1, 0.91])
out_png = ROOT / "results/str_gpu_benchmark.png"
plt.savefig(out_png, dpi=180, facecolor=BG)
print(f"Saved {out_png}")
