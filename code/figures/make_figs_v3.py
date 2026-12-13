"""Non-standard redesigns (v3): radar small multiples, alluvial flows, parallel coordinates, slope chart, bump chart.
Writes paper_additions/v3/*.png"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "ddr_nsxai/results"
O = Path(__file__).resolve().parent / "v3"; O.mkdir(exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
GRAY, LGRAY = "#9c9c9c", "#d0d0d0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#cccccc", "axes.titlesize": 10,
                     "axes.titleweight": "bold", "savefig.dpi": 300, "savefig.bbox": "tight"})

def radar_axes(ax, labels, rmax=1.0):
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=7.5, color=INK); ax.tick_params(axis="x", pad=6)
    ax.set_ylim(0, rmax); ax.set_yticks([.25, .5, .75, 1]); ax.set_yticklabels([])
    ax.grid(color=GRID); ax.spines["polar"].set_color("#cccccc")
    return np.r_[ang, ang[:1]]

# ---------- Fig 2: radar small multiples, one per VLM ----------
t = pd.read_csv(R / "paper_compare/table1_main_qa_numeric.csv")
COLS = [("lesion_presence_f1", "Presence"), ("lesion_location_f1", "Location"),
        ("supporting_evidence_f1", "Evidence"), ("overall_f1", "Overall\nF1"), ("overall_em", "Overall\nEM")]
def vals(m, c): r = t[(t.model == m) & (t.condition == c)].iloc[0]; return [r[k] for k, _ in COLS]
ours = vals("symbolic", "symbolic")
CONDS = [("direct", "image only", GRAY, "-", .18), ("grounded_pred", "image + pred. ROIs", BLUE, "-", .10),
         ("evidence_only", "pred. ROIs only", AQUA, (0, (2, 1.5)), 0), ("grounded_gold", "image + gold ROIs (oracle)", ORANGE, "-", 0)]
MODELS = [("qwen3vl_8b", "Qwen3-VL-8B"), ("internvl35_8b", "InternVL3.5-8B"),
          ("lingshu_7b", "Lingshu-7B (medical)"), ("llavamed_7b", "LLaVA-Med-7B (medical)")]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.6), subplot_kw=dict(polar=True))
for ax, (m, ml) in zip(axs, MODELS):
    ang = radar_axes(ax, [c for _, c in COLS])
    for c, cl, col, ls, a in CONDS:
        v = vals(m, c); v = v + v[:1]
        ax.plot(ang, v, color=col, lw=1.8, ls=ls, label=cl)
        if a: ax.fill(ang, v, color=col, alpha=a)
    ax.plot(ang, ours + ours[:1], color=INK, lw=1.1, ls=(0, (1, 1.5)), label="Neuro-symbolic (ours)")
    ax.set_title(ml, pad=18, fontsize=9.5)
axs[0].set_rlabel_position(36)
axs[0].set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=6.5, color=INK2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(.5, -.06))
fig.tight_layout(w_pad=2.5); fig.savefig(O / "Fig2_qa_radar_multiples.png"); plt.close(fig)

# ---------- Fig 3: alluvial (Sankey) flows of positive answers under erasure ----------
f4 = pd.read_csv(R / "paper_compare/table4_faithfulness.csv")
gc = json.load(open(R / "compare/gradcam_summary.json"))
n_ns = int(f4.iloc[0]["n"]); c_ns = f4.iloc[0]["Cited removal flip"]; k_ns = f4.iloc[0]["Control removal flip"]
n_gc = int(gc["cf_n_paired"]); c_gc = gc["cf_cited_flip"]; k_gc = gc["cf_control_flip"]
n_vl = int(f4.iloc[1]["n"])
PANELS = [("Neuro-symbolic\n(pixel erasure)", n_ns, c_ns, k_ns, BLUE),
          ("Grad-CAM classifier\n(pixel erasure)", n_gc, c_gc, k_gc, GRAY),
          ("Each of the 4 VLMs\n(ROI-text removal)", n_vl, 1.0, 0.0, ORANGE)]

def band(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha):
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha))

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (title, n, cf, kf, col) in zip(axs, PANELS):
    ax.set_xlim(-.05, 1.35); ax.set_ylim(-.06, 1.02); ax.axis("off"); ax.set_title(title, fontsize=9.5)
    gap, W = .08, .06
    # left nodes: cited (top), control (bottom); each scaled to half height
    H = (1 - gap) / 2
    cit_top, ctl_top = 1.0, 1.0 - H - gap
    flows = {"cit_flip": cf * H, "cit_keep": (1 - cf) * H, "ctl_flip": kf * H, "ctl_keep": (1 - kf) * H}
    flip_tot, keep_tot = flows["cit_flip"] + flows["ctl_flip"], flows["cit_keep"] + flows["ctl_keep"]
    rgap = 1 - flip_tot - keep_tot
    flip_top, keep_top = 1.0, 1.0 - flip_tot - rgap
    for y, lab in [(cit_top, f"cited evidence\nerased (n={n})"), (ctl_top, f"control region\nerased (n={n})")]:
        ax.add_patch(Rectangle((0, y - H), W, H, color=INK2)); ax.text(-.02, y - H / 2, lab, ha="right", va="center", fontsize=7.5)
    if flip_tot > 0: ax.add_patch(Rectangle((1, flip_top - flip_tot), W, flip_tot, color=col))
    ax.add_patch(Rectangle((1, keep_top - keep_tot), W, keep_tot, color=LGRAY))
    # bands
    yl, yf, yk = cit_top, flip_top, keep_top
    band(ax, W, yl, yl - flows["cit_flip"], 1, yf, yf - flows["cit_flip"], col, .55); yf -= flows["cit_flip"]
    band(ax, W, yl - flows["cit_flip"], yl - H, 1, yk, yk - flows["cit_keep"], LGRAY, .6); yk -= flows["cit_keep"]
    yl = ctl_top
    if flows["ctl_flip"] > 0:
        band(ax, W, yl, yl - flows["ctl_flip"], 1, yf, yf - flows["ctl_flip"], col, .9)
    band(ax, W, yl - flows["ctl_flip"], yl - H, 1, yk, yk - flows["ctl_keep"], LGRAY, .6)
    ax.text(1 + W + .03, flip_top - flip_tot / 2, f"answer flipped\ncited {cf:.0%} · control {kf:.0%}", va="center", fontsize=7.5, color=INK)
    ax.text(1 + W + .03, keep_top - keep_tot / 2, "answer kept", va="center", fontsize=7.5, color=INK2)
fig.tight_layout(w_pad=6); fig.savefig(O / "Fig3_faithfulness_alluvial.png"); plt.close(fig)

# ---------- Fig 4: parallel coordinates for the loss ablation ----------
p = pd.read_csv(R / "loss_ablation/per_run.csv")
V = [("base", "Baseline", GRAY), ("cf", "+ L_cf", AQUA), ("full", "Full, k = 4 (selected)", BLUE), ("lam_e025_l050_k16", "Full, k = 16", ORANGE)]
AX = [("macro_dice", "Macro\nDice"), ("MA_sens", "MA\nsensitivity"), ("MA_spec", "MA\nspecificity"), ("presence_macro_BA", "Presence\nbal. acc."),
      ("location_f1", "Location\nset-F1"), ("qa_em", "QA\nexact match"), ("proof_f1", "Proof\nF1"), ("cf_gap", "Faithfulness\ngap")]
sub = p[p.variant.isin([v for v, _, _ in V])]
lo = {k: sub[k].min() for k, _ in AX}; hi = {k: sub[k].max() for k, _ in AX}
for k in lo: pad = (hi[k] - lo[k]) * .08; lo[k] -= pad; hi[k] += pad
norm = lambda k, x: (x - lo[k]) / (hi[k] - lo[k])
fig, ax = plt.subplots(figsize=(10, 4.2)); xs = np.arange(len(AX))
for x, (k, lab) in zip(xs, AX):
    ax.axvline(x, color="#cccccc", lw=1, zorder=1)
    ax.text(x, -.07, f"{lo[k]:.2f}", ha="center", va="top", fontsize=7, color=INK2)
    ax.text(x, 1.07, f"{hi[k]:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
for v, vl, col in V:
    d = p[p.variant == v]
    for _, r in d.iterrows():
        ax.plot(xs, [norm(k, r[k]) for k, _ in AX], color=col, lw=.8, alpha=.35, zorder=2)
    mean = [norm(k, d[k].mean()) for k, _ in AX]
    ax.plot(xs, mean, color=col, lw=2.6, zorder=3, label=vl, marker="o", ms=5, mec="white", mew=1)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in AX], fontsize=8, color=INK); ax.xaxis.tick_top(); ax.tick_params(length=0, pad=14)
ax.set_yticks([]); ax.set_ylim(-.12, 1.12); ax.set_xlim(-.3, len(AX) - .7)
for s in ax.spines.values(): s.set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=4, frameon=False, fontsize=8)
fig.savefig(O / "Fig4_loss_parallel_coords.png"); plt.close(fig)

# ---------- Fig 6: slope chart, baseline ROIs -> reasoner-aligned ROIs ----------
vv = pd.read_csv(R / "loss_ablation/vlm_full_vs_base_rois.csv"); vv = vv[vv.metric == "exact"]
base_em = {("symbolic", "symbolic"): .570, ("qwen3vl_8b", "grounded_pred"): .564, ("qwen3vl_8b", "evidence_only"): .563,
           ("internvl35_8b", "grounded_pred"): .564, ("internvl35_8b", "evidence_only"): .565}
nm = {("symbolic", "symbolic"): ("Neuro-symbolic", BLUE, "-"), ("qwen3vl_8b", "grounded_pred"): ("Qwen3-VL · image + ROIs", ORANGE, "-"),
      ("qwen3vl_8b", "evidence_only"): ("Qwen3-VL · ROIs only", ORANGE, (0, (3, 2))),
      ("internvl35_8b", "grounded_pred"): ("InternVL3.5 · image + ROIs", AQUA, "-"),
      ("internvl35_8b", "evidence_only"): ("InternVL3.5 · ROIs only", AQUA, (0, (3, 2)))}
def repel(ys, gap):
    order = np.argsort(ys); out = np.array(ys, float)
    for _ in range(50):
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap: m = (out[a] + out[b]) / 2; out[a], out[b] = m - gap / 2, m + gap / 2
    return out
fig, ax = plt.subplots(figsize=(6.2, 4.0))
rows = list(vv.itertuples()); L, Rr = [], []
for r in rows:
    b = base_em[(r.model, r.cond)]; a = b + r.delta; lab, col, ls = nm[(r.model, r.cond)]
    ax.plot([0, 1], [b, a], color=col, lw=2.2 if r.model == "symbolic" else 1.6, ls=ls, marker="o", ms=6, mec="white", mew=1, zorder=3)
    L.append((b, lab, col)); Rr.append((a, f"{lab}:  {b:.3f} → {a:.3f}  (+{r.delta:.3f}, p = {r.mcnemar_p:.3f})", col))
for side, items, x, ha in [(1, Rr, 1.04, "left")]:
    ys = repel([y for y, _, _ in items], .0028)
    for (y0, lab, col), y in zip(items, ys):
        ax.text(x, y, f"{y0:.3f}" if side == 0 else lab, ha=ha, va="center", fontsize=7.5, color=INK)
        ax.plot([side, x], [y0, y], color=col, lw=.6, alpha=.6)
ax.set_xlim(-.1, 2.3); ax.set_ylim(.556, .596)
ax.set_xticks([0, 1]); ax.set_xticklabels(["ROIs from\nbaseline segmenter", "ROIs from\nreasoner-aligned segmenter"], fontsize=8, color=INK)
ax.set_yticks([]); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
for x in (0, 1): ax.axvline(x, color="#cccccc", lw=1, zorder=1)
ax.set_title("QA exact match (test, seed 42)", fontsize=9.5, loc="left")
fig.savefig(O / "Fig6_vlm_rois_slope.png"); plt.close(fig)

# ---------- Fig 7: bump chart of rank per lesion type ----------
pub = [("HED", [.4252, .2014, .0652, .1301], LGRAY), ("DeepLabV3+", [.5405, .3789, .0316, .2185], LGRAY),
       ("UNet", [.5505, .3899, .0334, .2455], LGRAY), ("L-Seg", [.5645, .3588, .1174, .2654], GRAY),
       ("RTNet", [.5671, .3656, .1176, .2943], INK2),
       ("Ours, baseline loss", [.5687, .4305, .0950, .4696], BLUE), ("Ours, reasoner-aligned", [.5658, .4093, .0736, .4888], ORANGE)]
cols = ["Hard\nexudate", "Haemorrhage", "Micro-\naneurysm", "Soft\nexudate", "Mean"]
M = np.array([v + [np.mean(v)] for _, v, _ in pub])
rank = (-M).argsort(0).argsort(0) + 1
fig, ax = plt.subplots(figsize=(8, 3.9))
for i, (name, _, col) in enumerate(pub):
    ours_ = name.startswith("Ours")
    ax.plot(range(5), rank[i], color=col, lw=3.2 if ours_ else 1.6, zorder=3 if ours_ else 2, solid_capstyle="round")
    for j in range(5):
        ax.scatter(j, rank[i, j], s=430 if ours_ else 330, color=col, zorder=4, edgecolor="white", lw=1.5)
        ax.text(j, rank[i, j], f"{M[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.5, zorder=5,
                color="white" if col not in (LGRAY,) else INK, fontweight="bold" if ours_ else "normal")
    ax.text(-.3, rank[i, 0], name, ha="right", va="center", fontsize=8, color=INK, fontweight="bold" if ours_ else "normal")
    ax.text(4.3, rank[i, 4], f"#{rank[i, 4]}", ha="left", va="center", fontsize=8, color=INK2)
ax.set_ylim(7.6, .4); ax.set_xlim(-.4, 4.6); ax.set_yticks([])
ax.set_xticks(range(5)); ax.set_xticklabels(cols, fontsize=8, color=INK); ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.text(2, 8.05, "Rank by pixel AUC-PR on the DDR test split (1 = best); circles show AUC-PR.", ha="center", fontsize=7.5, color=INK2)
fig.savefig(O / "Fig7_published_segmentation_bump.png"); plt.close(fig)
print(sorted(x.name for x in O.glob("*.png")))
