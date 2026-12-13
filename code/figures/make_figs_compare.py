import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
from pathlib import Path
O = Path(__file__).resolve().parent
L = ["EX", "HE", "MA", "SE"]
pub = {"HED": [.4252, .2014, .0652, .1301], "DeepLab v3+": [.5405, .3789, .0316, .2185], "UNet": [.5505, .3899, .0334, .2455],
       "L-Seg": [.5645, .3588, .1174, .2654], "RTNet": [.5671, .3656, .1176, .2943],
       "Ours, baseline loss (3 seeds)": [.5687, .4305, .0950, .4696], "Ours, reasoner-aligned (3 seeds)": [.5658, .4093, .0736, .4888]}
err = {"Ours, baseline loss (3 seeds)": [.0014, .0535, .0040, .0376], "Ours, reasoner-aligned (3 seeds)": [.0137, .0286, .0128, .0132]}
cols = ["#d5d8dc", "#b2babb", "#99a3a4", "#7f8c8d", "#566573", "#2c6fbb", "#c0392b"]
fig, ax = plt.subplots(figsize=(7.5, 3.8)); w = .12; x = np.arange(4)
for i, (k, v) in enumerate(pub.items()):
    ax.bar(x + (i - 3) * w, v, w, label=k, color=cols[i], yerr=err.get(k), capsize=2)
ax.set_xticks(x); ax.set_xticklabels(["Hard exudate", "Haemorrhage", "Microaneurysm", "Soft exudate"]); ax.set_ylabel("Pixel AUC-PR (DDR test)")
ax.legend(fontsize=7, ncol=2); ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(O / "Fig_D_published_segmentation.png", dpi=300)
m = ["Faithfulness gap", "Evidence precision", "Pointing-game hit", "Location set-F1", "QA set-F1"]
g = [.427, .052, .231, .528, .650]; o = [.705, .827, .907, .661, .740]
fig, ax = plt.subplots(figsize=(7, 3.5)); x = np.arange(len(m))
b1 = ax.bar(x - .2, g, .4, label="Grad-CAM classifier", color="#95a5a6"); b2 = ax.bar(x + .2, o, .4, label="Neuro-symbolic (ours)", color="#2c6fbb")
ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(m, fontsize=9); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(O / "Fig_E_gradcam_vs_ours.png", dpi=300)
