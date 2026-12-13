"""Non-bar redesigns of the paper figures. Writes paper_additions/v2/*.png"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "ddr_nsxai/results"
O = Path(__file__).resolve().parent / "v2"; O.mkdir(exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
GRAY = "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#cccccc", "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "savefig.dpi": 300, "savefig.bbox": "tight"})

def clean(ax, grid="x"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=.8, zorder=0)
    ax.set_axisbelow(True)

def heat(ax, M, rows, cols, fmt="{:.2f}", vmin=0, vmax=1, best_col=True):
    im = ax.imshow(M, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v): continue
            frac = (v - vmin) / (vmax - vmin)
            bold = best_col and v == np.nanmax(M[:, j])
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if frac > .55 else INK, fontweight="bold" if bold else "normal")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    return im

# ---------- Fig 2 (+ Fig 9): QA heatmap, all systems x conditions ----------
t = pd.read_csv(R / "paper_compare/table1_main_qa_numeric.csv")
MODELS = [("symbolic", "Neuro-symbolic"), ("qwen3vl_8b", "Qwen3-VL-8B"), ("internvl35_8b", "InternVL3.5-8B"),
          ("lingshu_7b", "Lingshu-7B (med.)"), ("llavamed_7b", "LLaVA-Med-7B (med.)")]
CONDS = [("direct", "image only"), ("grounded_pred", "image + pred. ROIs"), ("evidence_only", "pred. ROIs only"),
         ("grounded_gold", "image + gold ROIs †")]
COLS = [("lesion_presence_f1", "Presence"), ("lesion_location_f1", "Location"), ("supporting_evidence_f1", "Evidence"),
        ("overall_f1", "Overall F1"), ("overall_em", "Overall EM")]
rows, M, groups = [], [], []
for m, ml in MODELS:
    conds = [("symbolic", "pred. masks")] if m == "symbolic" else CONDS
    for c, cl in conds:
        r = t[(t.model == m) & (t.condition == c)]
        if r.empty: continue
        rows.append(f"{ml} · {cl}"); M.append([r.iloc[0][k] for k, _ in COLS]); groups.append(m)
M = np.array(M)
fig, ax = plt.subplots(figsize=(6.8, 0.33 * len(rows) + 1.2))
heat(ax, M, rows, [c for _, c in COLS], best_col=False)
for i in range(1, len(groups)):
    if groups[i] != groups[i - 1]: ax.axhline(i - .5, color=INK, lw=1.2)
ax.get_yticklabels()[0].set_fontweight("bold")
fig.savefig(O / "Fig2_qa_heatmap.png"); plt.close(fig)

# ---------- Fig 3: faithfulness dumbbell ----------
f4 = pd.read_csv(R / "paper_compare/table4_faithfulness.csv")
gc = json.load(open(R / "compare/gradcam_summary.json"))
def gget(d, *ks):
    for k in ks:
        if k in d: return d[k]
    for v in d.values():
        if isinstance(v, dict):
            x = gget(v, *ks)
            if x is not None: return x
gcit, gctl = gget(gc, "cf_cited_flip", "cited_flip"), gget(gc, "cf_control_flip", "control_flip")
if gcit is None: gcit, gctl = .448, .021
items = [("Neuro-symbolic\n(pixel erasure)", f4.iloc[0]["Cited removal flip"], f4.iloc[0]["Control removal flip"], BLUE),
         ("Grad-CAM classifier\n(pixel erasure)", gcit, gctl, GRAY)]
for _, r in f4.iloc[1:].iterrows():
    items.append((r.System.split(" (image")[0].replace(" (medical)", " (med.)") + "\n(ROI text removal)",
                  r["Cited removal flip"], r["Control removal flip"], ORANGE))
fig, ax = plt.subplots(figsize=(6.4, 3.4)); clean(ax)
for i, (lab, cit, ctl, col) in enumerate(items):
    y = len(items) - 1 - i
    ax.plot([ctl, cit], [y, y], color=col, lw=2, alpha=.45, zorder=2)
    ax.scatter(ctl, y, s=60, facecolor="white", edgecolor=col, lw=2, zorder=3)
    ax.scatter(cit, y, s=60, color=col, edgecolor="white", lw=1.2, zorder=4)
    ax.text(cit + .02, y, f"gap {cit - ctl:.2f}", va="center", fontsize=8, color=INK)
ax.axhline(len(items) - 2.5, color=INK2, lw=.6, ls=":")
ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items][::-1], fontsize=8)
ax.set_xlim(-.03, 1.18); ax.set_xticks(np.linspace(0, 1, 6)); ax.set_xlabel("Fraction of positive answers that flipped")
ax.scatter([], [], s=50, facecolor="white", edgecolor=INK2, lw=2, label="control removal")
ax.scatter([], [], s=50, color=INK2, label="cited-evidence removal")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False, fontsize=8)
fig.savefig(O / "Fig3_faithfulness_dumbbell.png"); plt.close(fig)

# ---------- Fig 4: loss ablation, per-seed dot plot (small multiples) ----------
p = pd.read_csv(R / "loss_ablation/per_run.csv")
V = [("base", "Baseline", GRAY), ("cf", "+ L_cf", AQUA), ("full", "Full (k = 4)", BLUE), ("lam_e025_l050_k16", "Full, k = 16", ORANGE)]
MET = [("MA_sens", "MA sensitivity"), ("MA_spec", "MA specificity"), ("qa_em", "QA exact match"),
       ("proof_f1", "Proof F1"), ("location_f1", "Location set-F1"), ("cf_gap", "Faithfulness gap")]
fig, axs = plt.subplots(1, len(MET), figsize=(10, 2.9), sharey=True)
rng = np.random.default_rng(0)
for ax, (k, title) in zip(axs, MET):
    clean(ax, grid="x")
    for i, (v, vl, col) in enumerate(V):
        vals = p[p.variant == v][k].values; y = len(V) - 1 - i
        ax.scatter(vals, y + rng.uniform(-.12, .12, len(vals)), s=18, color=col, alpha=.55, edgecolor="none", zorder=3)
        ax.plot([vals.mean()] * 2, [y - .28, y + .28], color=col, lw=2.5, zorder=4)
    ax.set_title(title, fontsize=9); ax.tick_params(axis="x", labelsize=7)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
axs[0].set_yticks(range(len(V))); axs[0].set_yticklabels([x[1] for x in V][::-1])
fig.tight_layout(w_pad=.8); fig.savefig(O / "Fig4_loss_seed_dots.png"); plt.close(fig)

# ---------- Fig 6: VLM with baseline vs reasoner-aligned ROIs, dumbbell ----------
vv = pd.read_csv(R / "loss_ablation/vlm_full_vs_base_rois.csv"); vv = vv[vv.metric == "exact"]
base_em = {("symbolic", "symbolic"): .570, ("qwen3vl_8b", "grounded_pred"): .564, ("qwen3vl_8b", "evidence_only"): .563,
           ("internvl35_8b", "grounded_pred"): .564, ("internvl35_8b", "evidence_only"): .565}
nm = {"symbolic": "Neuro-symbolic", "qwen3vl_8b": "Qwen3-VL-8B", "internvl35_8b": "InternVL3.5-8B"}
cn = {"symbolic": "", "grounded_pred": " · image + ROIs", "evidence_only": " · ROIs only"}
fig, ax = plt.subplots(figsize=(6.4, 2.9)); clean(ax)
rows = list(vv.itertuples())
for i, r in enumerate(rows):
    y = len(rows) - 1 - i; b = base_em[(r.model, r.cond)]; a = b + r.delta
    ax.annotate("", xy=(a, y), xytext=(b, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, mutation_scale=10))
    ax.scatter(b, y, s=45, color=GRAY, zorder=3); ax.scatter(a, y, s=45, color=BLUE, zorder=3)
    ax.text(a + .002, y, f"+{r.delta:.3f}  (p = {r.mcnemar_p:.3f})", va="center", fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([nm[r.model] + cn[r.cond] for r in rows][::-1], fontsize=8)
ax.set_xlim(.555, .612); ax.set_xlabel("QA exact match (test, seed 42)")
ax.scatter([], [], color=GRAY, label="ROIs from baseline segmenter"); ax.scatter([], [], color=BLUE, label="ROIs from reasoner-aligned segmenter")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False, fontsize=8)
fig.savefig(O / "Fig6_vlm_rois_dumbbell.png"); plt.close(fig)

# ---------- Fig 7: published segmentation heatmap ----------
pub = [("HED", [.4252, .2014, .0652, .1301]), ("DeepLabV3+", [.5405, .3789, .0316, .2185]), ("UNet", [.5505, .3899, .0334, .2455]),
       ("L-Seg", [.5645, .3588, .1174, .2654]), ("RTNet", [.5671, .3656, .1176, .2943]),
       ("Ours, baseline loss", [.5687, .4305, .0950, .4696]), ("Ours, reasoner-aligned", [.5658, .4093, .0736, .4888])]
M = np.array([v + [np.mean(v)] for _, v in pub])
fig, ax = plt.subplots(figsize=(6.0, 3.1))
heat(ax, M, [n for n, _ in pub], ["Hard\nexudate", "Haemor-\nrhage", "Micro-\naneurysm", "Soft\nexudate", "Mean"], fmt="{:.3f}", vmax=.6)
ax.axhline(4.5, color=INK, lw=1.2)
for lab in ax.get_yticklabels()[5:]: lab.set_fontweight("bold")
fig.savefig(O / "Fig7_published_segmentation_heatmap.png"); plt.close(fig)

# ---------- Fig 8: Grad-CAM vs ours radar ----------
labs = ["QA set-F1", "Location\nset-F1", "Proof F1", "Presence\nbal. acc.", "Faithfulness\ngap", "Evidence\nprecision", "Pointing-game\nhit"]
g = [.650, .528, .388, .727, .427, .052, .231]; o = [.740, .661, .535, .719, .705, .827, .907]
ang = np.linspace(0, 2 * np.pi, len(labs), endpoint=False).tolist(); ang += ang[:1]
fig, ax = plt.subplots(figsize=(5.0, 4.6), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
for vals, col, lab in [(g, GRAY, "Grad-CAM classifier"), (o, BLUE, "Neuro-symbolic (ours)")]:
    vv_ = vals + vals[:1]
    ax.plot(ang, vv_, color=col, lw=2, label=lab); ax.fill(ang, vv_, color=col, alpha=.15)
    ax.scatter(ang[:-1], vals, s=22, color=col, zorder=3)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(labs, fontsize=8, color=INK); ax.tick_params(axis="x", pad=12)
ax.set_rlabel_position(360 / len(labs) / 2)
for tl in ax.get_yticklabels(): tl.set_bbox(dict(facecolor="white", edgecolor="none", pad=1, alpha=.85))
ax.set_ylim(0, 1); ax.set_yticks([.25, .5, .75, 1]); ax.set_yticklabels(["0.25", "0.5", "0.75", "1"], fontsize=7)
ax.grid(color=GRID); ax.spines["polar"].set_color("#cccccc")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2, frameon=False, fontsize=8)
fig.savefig(O / "Fig8_gradcam_radar.png"); plt.close(fig)
print("written:", sorted(x.name for x in O.glob("*.png")))
