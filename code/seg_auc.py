"""Pixel-level AUC-PR / AUC-ROC per lesion on the DDR test split (protocol of published DDR segmentation tables:
one precision-recall / ROC curve over all test pixels, original image resolution).

    python seg_auc.py ddr_nsxai runs/base_s43 runs/full_s42 ...
Writes ddr_nsxai/results/compare/seg_auc.csv (one row per run).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from nb_namespace import HERE, load_ns

NB = 12000  # bins on the logit scale [-60, 60] (probability bins tie most background pixels and bias AUROC)
LO, HI = -60.0, 60.0
OUT = HERE / "ddr_nsxai" / "results" / "compare"
OUT.mkdir(parents=True, exist_ok=True)
runs = sys.argv[1:]
ns = load_ns(runs[0])
LES, frame = ns["LESION_CODES"], ns["frames"]["test"]
import os
if os.environ.get("SMOKE"):
    frame = frame.head(2)


def curves(pos, neg):
    # thresholds from high to low; cumulative TP/FP
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    P, N = tp[-1], fp[-1]
    tpr, fpr = tp / P, fp / N
    prec = tp / np.maximum(tp + fp, 1)
    rec = tpr
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))           # step-wise AP (area under PR)
    auroc = float(np.trapz(np.concatenate([[0], tpr]), np.concatenate([[0], fpr])))
    return ap, auroc


rows = []
for run in runs:
    ckpt = torch.load(Path(run) / "checkpoints" / "ddr_deeplabv3plus_best.pt", map_location=ns["DEVICE"])
    ns["model"].load_state_dict(ckpt["model"]); ns["model"].eval()
    pos = np.zeros((4, NB), np.int64); neg = np.zeros((4, NB), np.int64)
    for row in frame.itertuples(index=False):
        row = pd.Series(row._asdict())
        image, gold = ns["load_image_and_masks"](row)
        with torch.no_grad():
            x = ns["eval_transform"](image=image, mask=np.zeros((*image.shape[:2], 4), np.float32))["image"].unsqueeze(0).to(ns["DEVICE"])
            small = ns["model"](x)[0].float().cpu().numpy()
        h, w = image.shape[:2]
        logits = np.stack([cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR) for ch in small])
        for c in range(4):
            b = np.clip(((logits[c] - LO) / (HI - LO) * NB).astype(np.int64), 0, NB - 1).ravel()
            g = gold[..., c].astype(bool).ravel()
            pos[c] += np.bincount(b[g], minlength=NB); neg[c] += np.bincount(b[~g], minlength=NB)
    r = {"run": str(run)}
    for c, l in enumerate(LES):
        r[f"aupr_{l}"], r[f"auroc_{l}"] = curves(pos[c], neg[c])
    r["mAUPR"] = float(np.mean([r[f"aupr_{l}"] for l in LES]))
    print(r, flush=True)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "seg_auc.csv", index=False)
