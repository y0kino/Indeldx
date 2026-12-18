import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 7.6,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "text.color": "#1A1A1A",
    "axes.labelcolor": "#1A1A1A",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.45,
    "ytick.major.width": 0.45,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

W = 8.98 / 2.54
H = 5.60 * 0.70 / 2.54

SAND = "#D19C82"
ORANGE = "#CD713F"
LIME = "#CDE197"
GREEN = "#4E9C67"
PINK = "#CD528E"
INK = "#1A1A1A"
MUTED = "#5F5F5F"
RULE = "#B0B0B0"
ZEBRA = "#F2F2F0"


def frame(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color="#DDDDDA", linewidth=0.35, zorder=0)
    ax.set_axisbelow(True)


def zebra(ax, n, x0, x1):
    for i in range(n):
        if i % 2 == 0:
            ax.add_patch(Rectangle((x0, i - 0.5), x1 - x0, 1.0,
                                   facecolor=ZEBRA, edgecolor="none",
                                   zorder=0))


# ---------------------------------------------------------------- Figure 1
props = ["Flanking confidence", "Global confidence", "Minimum confidence",
         "Side-chain burial", "Contact count", "Distance to centroid"]
val = [-0.651, -0.608, -0.609, -0.475, -0.516, 0.530]
cols = [GREEN] * 5 + [ORANGE]
same = [98, 98, 98, 98, 95, 94]

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.300, 0.235, 0.640, 0.720])

zebra(ax, len(props), -0.95, 1.10)
ax.axvspan(-0.90, 0, color=GREEN, alpha=0.055, linewidth=0, zorder=1)
ax.axvspan(0, 1.10, color=ORANGE, alpha=0.055, linewidth=0, zorder=1)

y = np.arange(len(props))[::-1]
ax.axvline(0, color="#4A4A4A", linewidth=0.6, zorder=1)
for yy, v, c in zip(y, val, cols):
    ax.plot([0, v], [yy, yy], color=c, linewidth=1.25,
            solid_capstyle="butt", zorder=2)
    ax.plot([v], [yy], marker="o", markersize=4.0, color=c,
            markeredgecolor="white", markeredgewidth=0.85, zorder=3)
    dx = -0.026 if v < 0 else 0.026
    ax.text(v + dx, yy, f"{v:+.3f}", va="center",
            ha="right" if v < 0 else "left", fontsize=7.2, color=INK)
for yy, s in zip(y, same):
    ax.text(1.085, yy, f"{s}%", va="center", ha="right", fontsize=7.1,
            color=MUTED)

ax.set_yticks(y)
ax.set_yticklabels(props)
ax.set_ylim(-0.58, len(props) - 0.42)
ax.set_xlim(-0.95, 1.10)
ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
ax.set_xticklabels(["$-0.6$", "$-0.3$", "0", "0.3", "0.6"])
ax.set_xlabel("Median rank correlation with tolerance", labelpad=2,
              fontsize=7.4)

ax.text(1.090, len(props) - 0.46, "same sign", ha="right", va="bottom",
        fontsize=6.9, color=MUTED, style="italic")

frame(ax, "x")
fig.savefig("Fig/fig_struct.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
beta = [0, 0.10, 0.20, 0.25, 0.30, 0.50, 1.00]
score = [0.5635, 0.5684, 0.5700, 0.5694, 0.5683, 0.5601, 0.5263]
xs = np.arange(len(beta))

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.115, 0.230, 0.845, 0.690])

ax.axvspan(1.0, 3.0, color=LIME, alpha=0.45, linewidth=0, zorder=0)
ax.text(2.0, 0.5200, "plateau", ha="center", va="bottom", fontsize=6.8,
        color="#4A7A55", style="italic")

frame(ax, "y")

ax.axhline(0.5635, color=RULE, linewidth=0.6, linestyle=(0, (3, 2)),
           zorder=2)
ax.text(5.72, 0.5642, "site axis only", ha="right", va="bottom",
        fontsize=6.9, color=MUTED)

ax.plot(xs, score, color=GREEN, linewidth=1.35, zorder=4)
ax.plot(xs, score, linestyle="none", marker="o", markersize=3.3,
        markerfacecolor="white", markeredgecolor=GREEN,
        markeredgewidth=1.0, zorder=5)

ax.plot([2], [0.5700], marker="o", markersize=4.8, color=PINK,
        markeredgecolor="white", markeredgewidth=0.85, zorder=7)
ax.axvline(2, color=PINK, linewidth=0.45, linestyle=(0, (1.5, 2)),
           zorder=3)

ax.annotate("best 0.5700 at $\\beta=0.20$", xy=(2, 0.5704),
            xytext=(0.55, 0.5755), ha="left", va="bottom", fontsize=7.1,
            color=PINK,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white",
                      edgecolor="none", alpha=0.93),
            arrowprops=dict(arrowstyle="-", color=PINK, linewidth=0.45,
                            shrinkA=1.0, shrinkB=3.6), zorder=6)

ax.annotate("", xy=(6, 0.5263), xytext=(6, 0.5635),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=0.7,
                            shrinkA=1.2, shrinkB=2.2, mutation_scale=5),
            zorder=3)
ax.text(5.84, 0.5306, "$-6.60\\%$", ha="right", va="center",
        fontsize=7.3, color=ORANGE)

for x, v in zip(xs, score):
    if x in (0, 2, 6):
        continue
    ax.plot([x], [v], linestyle="none", marker=".", markersize=2.0,
            color=GREEN, zorder=5)

ax.set_xticks(xs)
ax.set_xticklabels(["0", "0.10", "0.20", "0.25", "0.30", "0.50", "1.00"])
ax.set_xlim(-0.40, 6.40)
ax.set_ylim(0.5180, 0.5805)
ax.set_yticks([0.52, 0.54, 0.56, 0.58])
ax.set_xlabel("Edit-axis weight $\\beta$", labelpad=2, fontsize=7.4)
ax.set_ylabel("Total score", labelpad=2, fontsize=7.4)
fig.savefig("Fig/fig_beta.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig = plt.figure(figsize=(W, H))
a1 = fig.add_axes([0.253, 0.300, 0.300, 0.555])
a2 = fig.add_axes([0.725, 0.245, 0.204, 0.610])

names = ["ESM3-1.4B", "ESM2-650M", "PoET", "IndelDx"]
tot = [0.4140, 0.4925, 0.5245, 0.5756]
cols = [SAND, SAND, SAND, GREEN]
yy = np.arange(len(names))[::-1]

zebra(a1, len(names), 0.365, 0.63)
frame(a1, "x")
a1.axvline(0.5756, color=GREEN, linewidth=0.55, linestyle=(0, (2.5, 2)),
           zorder=2)

for i, v, c in zip(yy, tot, cols):
    a1.plot([0.378, v], [i, i], color=c, linewidth=1.25,
            solid_capstyle="butt", zorder=3)
    a1.plot([v], [i], marker="o", markersize=3.9, color=c,
            markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    a1.text(v + 0.009, i, f"{v:.3f}", va="center", ha="left",
            fontsize=7.1, color=INK)

a1.set_yticks(yy)
a1.set_yticklabels(names)
a1.set_ylim(-2.95, len(names) - 0.42)
a1.set_xlim(0.365, 0.63)
a1.set_xticks([0.40, 0.50, 0.60])
a1.set_xticklabels(["0.40", "0.50", "0.60"], fontsize=6.6)
a1.set_xlabel("Total score", labelpad=2, fontsize=7.4)

rows = ["ESM2  site", "ESM2  edit", "ESM3  site", "ESM3  edit"]
vals = [0.5755, 0.1099, 0.5314, 0.0474]
rc = [GREEN, ORANGE, GREEN, ORANGE]
yy2 = np.arange(len(rows))[::-1]

zebra(a2, len(rows), 0, 0.86)
frame(a2, "x")
for i, v, c in zip(yy2, vals, rc):
    a2.plot([0, v], [i, i], color=c, linewidth=1.25,
            solid_capstyle="butt", zorder=3)
    a2.plot([v], [i], marker="o", markersize=3.9, color=c,
            markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    a2.text(v + 0.024, i, f"{v:.3f}", va="center", ha="left",
            fontsize=7.0, color=INK)

a2.set_yticks(yy2)
a2.set_yticklabels(rows, fontsize=6.9)
a2.set_ylim(-0.58, len(rows) - 0.42)
a2.set_xlim(0, 0.86)
a2.set_xticks([0, 0.2, 0.4])
a2.set_xlabel("Component score", labelpad=2, fontsize=7.4)

h1 = plt.Line2D([], [], color=GREEN, marker="o", markersize=3.0,
                linewidth=1.0, label="site component")
h2 = plt.Line2D([], [], color=ORANGE, marker="o", markersize=3.0,
                linewidth=1.0, label="edit component")
fig.legend(handles=[h1, h2], loc="center", bbox_to_anchor=(0.470, 0.945),
           ncol=2, handlelength=0.80, handletextpad=0.26,
           columnspacing=0.55, borderpad=0.0, fontsize=6.4)

fig.text(0.069, 0.885, "a", fontsize=8.6, fontweight="bold",
         va="bottom", ha="left")
fig.text(0.697, 0.885, "b", fontsize=8.6, fontweight="bold",
         va="bottom", ha="left")

fig.savefig("Fig/fig_newmodels.pdf")
plt.close(fig)

print("ok")
# ---------------------------------------------------------------- Figure 4
# Internal ablation as a waterfall: where the gain comes from.
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.115, 0.245, 0.845, 0.615])

# (label, absolute value or delta, kind)
steps = [
    ("PoET\nbest published", 0.5169, "abs"),
    ("24-model\nensemble", +0.0061, "delta"),
    ("Uncoupled\n$w=0.5$", +0.0262, "delta"),
    ("Structure\nsite part", +0.0068, "delta"),
    ("IndelDx\nfive sources", +0.0219, "delta"),
]

xs = np.arange(len(steps))
running = 0.0
bottoms, heights, colors, tops = [], [], [], []
for i, (lab, v, kind) in enumerate(steps):
    if kind == "abs":
        bottoms.append(0.0)
        heights.append(v)
        running = v
        colors.append(SAND)
    else:
        bottoms.append(running)
        heights.append(v)
        running += v
        colors.append(GREEN if i < len(steps) - 1 else GREEN)
    tops.append(running)

for i in range(len(steps)):
    ax.bar(xs[i], heights[i], bottom=bottoms[i], width=0.56,
           color=colors[i], linewidth=0, zorder=3)
    # connectors
    if i < len(steps) - 1:
        ax.plot([xs[i] + 0.28, xs[i + 1] - 0.28], [tops[i], tops[i]],
                color=RULE, linewidth=0.5, linestyle=(0, (2, 2)), zorder=2)

# value labels
ax.text(0, 0.5169 + 0.004, "0.5169", ha="center", va="bottom", fontsize=6.0,
        color=INK)
for i, (lab, v, kind) in enumerate(steps[1:], start=1):
    ax.text(xs[i], tops[i] + 0.004, "%.4f" % tops[i], ha="center", va="bottom",
            fontsize=6.0, color=INK,
            fontweight="bold" if i == len(steps) - 1 else "normal")


# reference: structural features alone
ax.axhline(0.4110, color=ORANGE, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
ax.text(len(steps) - 0.42, 0.4110 + 0.003, "structure alone 0.4110",
        ha="right", va="bottom", fontsize=5.6, color=ORANGE)

ax.set_xticks(xs)
ax.set_xticklabels([s[0] for s in steps], fontsize=5.9)
ax.set_ylim(0.38, 0.625)
ax.set_xlim(-0.62, len(steps) - 0.38)
ax.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60])
ax.set_ylabel("Total score", labelpad=2, fontsize=6.2)
frame(ax, "y")
fig.savefig("Fig/fig_ablation.pdf")
plt.close(fig)
print("ablation ok")

# ---------------------------------------------------------------- Figure 5
# Pathogenic rate by pLDDT bin: the operating characteristic of the criterion.
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.145, 0.245, 0.640, 0.660])

mids = [25, 60, 75, 85, 95]
rate = [23.5, 42.9, 84.6, 88.2, 99.2]
ns = [68, 21, 13, 34, 120]
labels = ["<50", "50-70", "70-80", "80-90", ">90"]

ax.axvspan(0, 50, color=SAND, alpha=0.16, linewidth=0, zorder=0)
ax.axvspan(70, 100, color=GREEN, alpha=0.12, linewidth=0, zorder=0)

ax.plot(mids, rate, color=GREEN,
        linewidth=1.3, zorder=4)
ax.plot(mids, rate, linestyle="none", marker="o", markersize=4.2,
        color=GREEN, markeredgecolor="white", markeredgewidth=0.8, zorder=5)

# 80-90 and >90 are close in height; offset labels with short leaders
ax.annotate("88.2%", xy=(85, 88.2), xytext=(79, 103), ha="center",
            fontsize=6.2, arrowprops=dict(arrowstyle="-", color=MUTED,
            linewidth=0.4, shrinkA=1, shrinkB=3))
ax.annotate("99.2%", xy=(95, 99.2), xytext=(96.5, 108), ha="center",
            fontsize=6.2, arrowprops=dict(arrowstyle="-", color=MUTED,
            linewidth=0.4, shrinkA=1, shrinkB=3))
for x, y, tx, ty in ((25, 23.5, 6.0, -6.0), (60, 42.9, 6.0, -6.0),
                     (75, 84.6, 5.0, -6.0)):
    ax.text(x - 2, y + ty, "n=%d" % dict(zip(mids, ns))[x], ha="center",
            va="top", fontsize=5.5, color=MUTED)
ax.text(25, 23.5 + 6.0, "23.5%", ha="center", va="bottom", fontsize=6.2)
ax.text(60, 42.9 + 6.0, "42.9%", ha="center", va="bottom", fontsize=6.2)
ax.annotate("84.6%", xy=(75, 85.4), xytext=(60.5, 92), ha="center",
            fontsize=6.2, arrowprops=dict(arrowstyle="-", color=MUTED,
            linewidth=0.4, shrinkA=1, shrinkB=3))
ax.text(95 - 2, 99.2 - 6.5, "n=120", ha="center", va="top", fontsize=5.5,
        color=MUTED)
ax.text(85 + 6, 88.2 - 9.0, "n=34", ha="center", va="top", fontsize=5.5,
        color=MUTED)
ax.axhline(50, color=RULE, linewidth=0.5, linestyle=(0, (3, 2)), zorder=1)
ax.text(1, 51.5, "chance", ha="left", va="bottom", fontsize=5.6, color=MUTED,
        style="italic")

ax.set_xlim(0, 100)
ax.set_ylim(0, 118)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Local structural confidence (pLDDT)", labelpad=2, fontsize=6.2)
ax.set_ylabel("Share pathogenic (%)", labelpad=2, fontsize=6.2)
frame(ax, "y")
fig.savefig("Fig/fig_clinical.pdf")
plt.close(fig)
print("clinical ok")

# ---------------------------------------------------------------- Figure 4 (DDD schematic)
# CREBBP from the DDD novel set: backbone trace coloured by pLDDT, the three
# in-frame deletions marked, together with the DDD comparison bar chart.
import csv
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

cmap_plddt = LinearSegmentedColormap.from_list(
    "indeldx_plddt", ["#CD713F", "#D19C82", "#F2E6C8", "#8FBF7A", "#4E9C67"])

def load_ca(path):
    ca, bf, resi = [], [], []
    for line in open(path, errors="ignore"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                ca.append((float(line[30:38]), float(line[38:46]),
                           float(line[46:54])))
                bf.append(float(line[60:66]))
                resi.append(int(line[22:26]))
            except ValueError:
                pass
    return np.array(ca), np.array(bf), np.array(resi)

caffe = r"D:/arxiv_llm_db/bio_survey_2026/_clinvar_probe/af_pdb/Q92793.pdb"
ca, bf, resi = load_ca(caffe)
cen = ca - ca.mean(0)
u, sv, vt = np.linalg.svd(cen, full_matrices=False)
P = cen @ vt[:2].T
z = cen @ vt[2]

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.015, 0.12, 0.44, 0.82])
# draw segments sorted by depth so nearer parts sit on top
segs, vals, dep = [], [], []
for i in range(len(P) - 1):
    segs.append([P[i], P[i + 1]])
    vals.append(bf[i])
    dep.append(0.5 * (z[i] + z[i + 1]))
order = np.argsort(dep)
segs = [segs[i] for i in order]
vals = [vals[i] for i in order]
lc = LineCollection(segs, cmap=cmap_plddt, norm=Normalize(0, 100),
                    linewidth=1.05, alpha=0.95, zorder=2)
lc.set_array(np.array(vals))
ax.add_collection(lc)
ax.autoscale()
ax.set_aspect("equal")
ax.axis("off")

marks = [(1786, 81.19, True), (2215, 38.0, False), (2247, 31.7, False)]
for pos, pv, path in marks:
    i = int(np.where(resi == pos)[0][0])
    col = GREEN if path else ORANGE
    ax.plot([P[i, 0]], [P[i, 1]], marker="o", markersize=6.2,
            markerfacecolor="white", markeredgecolor=col,
            markeredgewidth=1.6, zorder=6)
    ax.plot([P[i, 0]], [P[i, 1]], marker="o", markersize=2.2,
            color=col, zorder=7)
lab_xy = {1786: (-70, 78), 2215: (44, -46), 2247: (-80, 30)}
for pos, pv, path in marks:
    i = int(np.where(resi == pos)[0][0])
    col = GREEN if path else ORANGE
    txt = "%d  pLDDT %.0f" % (pos, pv)
    tx, ty = lab_xy[pos]
    ax.annotate(txt, xy=(P[i, 0], P[i, 1]), xytext=(tx, ty),
                fontsize=5.8, color=col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=col, linewidth=0.6,
                                shrinkA=1, shrinkB=2.5),
                annotation_clip=False)
ax.set_xlim(-104, 92)
ax.set_ylim(-92, 100)

fig.text(0.012, 0.975, "a", fontsize=8.6, fontweight="bold", va="top")
ax.text(0.99, 0.985, "CREBBP (DDD cohort)", transform=ax.transAxes,
        fontsize=6.4, va="top", ha="right", color=INK)

# marker legend
h1 = plt.Line2D([], [], marker="o", linestyle="none", markersize=4.6,
                markerfacecolor="white", markeredgecolor=GREEN,
                markeredgewidth=1.2, label="pathogenic")
h2 = plt.Line2D([], [], marker="o", linestyle="none", markersize=4.6,
                markerfacecolor="white", markeredgecolor=ORANGE,
                markeredgewidth=1.2, label="benign")
ax.legend(handles=[h1, h2], loc="lower left", bbox_to_anchor=(-0.04, 0.02),
          ncol=2, handlelength=0.9, handletextpad=0.25,
          columnspacing=0.8, borderpad=0.1, fontsize=5.6)

# colour bar
cax = fig.add_axes([0.155, 0.030, 0.235, 0.018])
sm = plt.cm.ScalarMappable(cmap=cmap_plddt, norm=Normalize(0, 100))
cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
cb.outline.set_linewidth(0.3)
cb.set_ticks([0, 50, 100])
cb.ax.tick_params(labelsize=5.2, width=0.3, length=1.6)
cb.set_label("pLDDT", fontsize=5.6, labelpad=0.5)
cax.xaxis.set_label_position("top")

# right panel: DDD AUROC bar
ax2 = fig.add_axes([0.600, 0.180, 0.385, 0.720])
names = ["IndelDx", "VEST", "PROVEAN", "CAPICE", "CADD", "MT2021",
         "MutPred", "SIFT", "FATHMM", "VVP"]
vals2 = [0.848, 0.810, 0.785, 0.768, 0.721, 0.667, 0.588, 0.585, 0.557, 0.540]
cols2 = [GREEN] + [SAND] * 9
yy = np.arange(len(names))[::-1]
ax2.barh(yy, vals2, height=0.62, color=cols2, linewidth=0)
for yv, v in zip(yy, vals2):
    ax2.text(v + 0.006, yv, "%.3f" % v, va="center", ha="left", fontsize=5.7)
ax2.set_yticks(yy)
ax2.set_yticklabels(names, fontsize=5.7)
ax2.set_xlim(0.40, 0.955)
ax2.set_ylim(-0.6, len(names) - 0.4)
ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax2.set_xlabel("AUROC on DDD 2-3-residue deletions", fontsize=6.2, labelpad=2)
ax2.axvline(0.848, color=GREEN, linewidth=0.5, linestyle=(0, (3, 2)),
            zorder=1)
frame(ax2, "x")
fig.text(0.565, 0.975, "b", fontsize=8.6, fontweight="bold", va="top")

fig.savefig("Fig/fig_ddd.pdf")
plt.close(fig)
print("ddd ok")

# ---------------------------------------------------------------- Figure: family proteins
# One real protein per family row of Table 3, backbone trace coloured by pLDDT.
import os
PGD = "D:/protein_datasets/proteingym/extracted_structures/ProteinGym_AF2_structures"
famdef = [
    ("cDNA display", "AMFR_HUMAN"),
    ("AAV2 capsid", "CAPSD_AAV2S"),
    ("BLAT", "BLAT_ECOLX"),
    ("A4 (Alzheimer)", "A4_HUMAN"),
    ("Other large", "HIS7_YEAST"),
    ("Other small", "P53_HUMAN"),
]

def ca_bf(path):
    ca, bf = [], []
    for line in open(path, errors="ignore"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                ca.append((float(line[30:38]), float(line[38:46]),
                           float(line[46:54])))
                bf.append(float(line[60:66]))
            except ValueError:
                pass
    return np.array(ca), np.array(bf)

fig, axes = plt.subplots(2, 3, figsize=(W, 2.55))
for ax, (lab, acc) in zip(axes.ravel(), famdef):
    ca, bf = ca_bf(os.path.join(PGD, acc + ".pdb"))
    cen = ca - ca.mean(0)
    u, sv, vt = np.linalg.svd(cen, full_matrices=False)
    Pr = cen @ vt[:2].T
    z = cen @ vt[2]
    segs, vals, dep = [], [], []
    for i in range(len(Pr) - 1):
        segs.append([Pr[i], Pr[i + 1]])
        vals.append(bf[i])
        dep.append(0.5 * (z[i] + z[i + 1]))
    order = np.argsort(dep)
    segs = [segs[i] for i in order]
    vals = [vals[i] for i in order]
    lc = LineCollection(segs, cmap=cmap_plddt, norm=Normalize(0, 100),
                        linewidth=0.55, alpha=0.95, zorder=2)
    lc.set_array(np.array(vals))
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlim(Pr[:, 0].min() - 6, Pr[:, 0].max() + 6)
    ax.set_ylim(Pr[:, 1].min() - 6, Pr[:, 1].max() + 6)
    ax.axis("off")
    ax.set_title(lab, fontsize=5.8, pad=1.5)
    ax.text(0.02, 0.02, acc, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=4.8, color=MUTED)
fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.01,
                    wspace=0.08, hspace=0.18)
fig.savefig("Fig/fig_family.pdf")
plt.close(fig)
print("family ok")
