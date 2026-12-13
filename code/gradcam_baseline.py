"""Published-method explanation baseline: lesion-presence classifier + Grad-CAM, scored exactly like the pipeline.

A multi-label classifier (ImageNet EfficientNet-B3 encoder, GAP + linear head; same encoder, input size,
augmentation and optimiser as the segmenter) is trained on image-level lesion presence. Its explanation is the
Grad-CAM map of the asked lesion (for a GAP-linear head Grad-CAM equals CAM). Thresholding the normalised map
at 0.5 gives explanation blobs, which are converted into ROIs with the same sectors, so the classifier answers
the identical 2,025 test questions:
  presence  = classifier probability >= per-lesion threshold (tuned on validation, favouring the baseline);
  location  = sectors of the Grad-CAM blobs of that lesion;  evidence = lesion types predicted present.
Faithfulness uses the same pixel-erasure test (Telea inpainting of the cited Grad-CAM region vs an equal-shape
lesion-free control). Evidence localisation (precision of cited pixels w.r.t. expert masks and pointing-game hits)
is computed for both Grad-CAM and the segmenter-based pipeline.

    python gradcam_baseline.py            -> ddr_nsxai/results/compare/gradcam_*
"""
import json
import sys
import time

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from nb_namespace import HERE, load_ns

OUT = HERE / "ddr_nsxai" / "results" / "compare"
OUT.mkdir(parents=True, exist_ok=True)
ns = load_ns(HERE / "ddr_nsxai")
CFG, DEVICE, LES = ns["CFG"], ns["DEVICE"], ns["LESION_CODES"]
frames, gold_qa, test_gold = ns["frames"], ns["gold_qa"], ns["test_gold"]
pres = gold_qa[gold_qa.question_type == "lesion_presence"]
LABELS = {i: np.array([float(((pres.image_id == i) & (pres.lesion_code == c) & (pres.answer == "yes")).any()) for c in LES], np.float32)
          for i in pres.image_id.unique()}
torch.manual_seed(42); np.random.seed(42)
import os
SMOKE = bool(os.environ.get("SMOKE"))
if SMOKE:  # CPU plumbing test only
    OUT = OUT / "smoke"; OUT.mkdir(exist_ok=True)
    frames = {"train": frames["train"].head(8), "val": frames["val"].head(8), "test": frames["test"].head(2)}
    for s_ in ("train", "val"):
        ns["datasets"][s_] = ns["DDRSegmentationDataset"](frames[s_], ns["datasets"][s_].transform)
    test_gold = test_gold[test_gold.image_id.isin(frames["test"].image_id)]
    ns["test_gold"] = test_gold


class CamNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(CFG.encoder, weights="imagenet")
        self.fc = nn.Linear(self.encoder.out_channels[-1], len(LES))

    def forward(self, x):
        a = self.encoder(x)[-1]
        return self.fc(a.mean((2, 3))), a

    def cams(self, a):  # Grad-CAM for a GAP-linear head: ReLU(sum_k w_ck A_k)
        return torch.relu(torch.einsum("ck,bkhw->bchw", self.fc.weight, a))


class Labelled(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        return item["image"], torch.from_numpy(LABELS[item["image_id"]])


net = CamNet().to(DEVICE)
ckpt_path = HERE / "ddr_nsxai" / "checkpoints" / ("gradcam_smoke.pt" if SMOKE else "gradcam_classifier_best.pt")
loaders = {s: DataLoader(Labelled(ns["datasets"][s]), batch_size=8, shuffle=s == "train", num_workers=0 if SMOKE else 8, drop_last=s == "train")
           for s in ("train", "val")}


@torch.no_grad()
def predict_loader(loader):
    net.eval(); P, Y = [], []
    for x, y in loader:
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            P.append(torch.sigmoid(net(x.to(DEVICE))[0]).float().cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


if not ckpt_path.exists():
    opt = torch.optim.AdamW(net.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    pos = np.stack([LABELS[i] for i in frames["train"].image_id]).mean(0)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / np.maximum(pos, 1e-3), device=DEVICE).clamp(max=10))
    best, stale = -1, 0
    for epoch in range(1 if SMOKE else 60):
        net.train(); t = time.time()
        for x, y in loaders["train"]:
            opt.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = crit(net(x.to(DEVICE))[0], y.to(DEVICE))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        p, y = predict_loader(loaders["val"])
        auc = float(np.nanmean([roc_auc_score(y[:, c], p[:, c]) if 0 < y[:, c].mean() < 1 else np.nan for c in range(4)]))
        print(f"epoch {epoch} loss {loss.item():.3f} val macro AUROC {auc:.4f} ({time.time() - t:.0f}s)", flush=True)
        if auc > best:
            best, stale = auc, 0
            torch.save({"model": net.state_dict(), "epoch": epoch, "val_auroc": auc}, ckpt_path)
        else:
            stale += 1
            if stale >= 12:
                break
ck = torch.load(ckpt_path, map_location=DEVICE)
net.load_state_dict(ck["model"]); net.eval()

# per-lesion threshold maximising validation balanced accuracy
p, y = predict_loader(loaders["val"])
THR = {}
for c, l in enumerate(LES):
    grid = np.linspace(0.05, 0.95, 91)
    ba = [np.nan_to_num(((p[:, c] >= t)[y[:, c] == 1].mean() + (p[:, c] < t)[y[:, c] == 0].mean()) / 2) for t in grid]
    THR[l] = float(grid[int(np.argmax(ba))])
print("thresholds", THR, "val AUROC", ck["val_auroc"], "epoch", ck["epoch"], flush=True)


@torch.no_grad()
def classify(image_rgb):
    x = ns["eval_transform"](image=image_rgb, mask=np.zeros((*image_rgb.shape[:2], 4), np.float32))["image"].unsqueeze(0).to(DEVICE)
    logits, a = net(x)
    cam = net.cams(a)[0].float().cpu().numpy()
    h, w = image_rgb.shape[:2]
    cams = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) for m in cam])
    cams = cams / np.maximum(cams.reshape(4, -1).max(1), 1e-8)[:, None, None]
    return torch.sigmoid(logits)[0].float().cpu().numpy(), cams


def cam_masks(prob, cams):
    return np.stack([(cams[c] >= 0.5) & (prob[c] >= THR[l]) for c, l in enumerate(LES)])


def provider(row, image, gold_masks_hwc):
    prob, cams = classify(image)
    return ns["masks_to_rois"](cam_masks(prob, cams), row.image_id)


preds, metrics = ns["evaluate_symbolic_qa"](frames["test"], test_gold, provider, desc="Grad-CAM QA")
scored = ns["score_proofs"](preds)
scored = scored[scored.question_type != "dataset_grade"]
scored.to_json(OUT / "gradcam_qa_predictions.jsonl", orient="records", lines=True)

# faithfulness (pixel erasure) + evidence localisation for Grad-CAM and for the segmenter pipeline
rng = np.random.default_rng(CFG.seed)
cf_rows, loc_rows = [], []
for row in frames["test"].itertuples(index=False):
    row = pd.Series(row._asdict())
    image, gold = ns["load_image_and_masks"](row)
    fov = ns["field_of_view"](image)
    prob, cams = classify(image)
    seg_probs, seg_pred = ns["predict_masks"](image)
    cm = cam_masks(prob, cams)
    for c, l in enumerate(LES):
        g = gold[..., c].astype(bool)
        g_near5, g_near15 = ns["dilate"](g, 5), ns["dilate"](g, 15)
        for system, region, score_map in (("gradcam", cm[c], cams[c]), ("pipeline", ns["kept_components"](seg_pred[c], CFG.min_component_pixels)[0].astype(bool), seg_probs[c])):
            if region.any() and g.any():  # true-positive presence: is the cited evidence on the lesion?
                yx = np.unravel_index(np.argmax(np.where(region, score_map, -1)), region.shape)
                loc_rows.append({"system": system, "image_id": row.image_id, "lesion_code": l,
                                 "evidence_precision": float((region & g_near5).sum() / region.sum()),
                                 "evidence_recall": float((region & g).sum() / g.sum()),
                                 "pointing_hit": bool(g_near15[yx]), "cited_area_frac": float(region.mean())})
        if not cm[c].any():
            continue
        union, components = ns["kept_components"](cm[c], 1)
        cited = ns["dilate"](union, 3)
        p_cit, _ = classify(ns["erase"](image, cited))
        rec = {"image_id": row.image_id, "lesion_code": l, "cited_area_frac": float(union.mean()),
               "prob_before": float(prob[c]), "prob_after_cited": float(p_cit[c]), "cited_flip": bool(p_cit[c] < THR[l])}
        forbidden = ns["dilate"](gold.any(-1).astype(bool) | union.astype(bool), 15)
        ctrl = ns["control_region"](components, forbidden, fov, rng)
        rec["control_available"] = ctrl is not None
        if ctrl is not None:
            p_ctl, _ = classify(ns["erase"](image, ns["dilate"](ctrl, 3)))
            rec.update(prob_after_control=float(p_ctl[c]), control_flip=bool(p_ctl[c] < THR[l]))
        cf_rows.append(rec)
cf = pd.DataFrame(cf_rows); loc = pd.DataFrame(loc_rows)
cf.to_csv(OUT / "gradcam_counterfactual_cases.csv", index=False)
loc.to_csv(OUT / "evidence_localisation_cases.csv", index=False)

paired = cf[cf.control_available]
summary = {
    "val_macro_auroc": ck["val_auroc"], "best_epoch": ck["epoch"], "thresholds": THR,
    "qa_em": float(scored.exact_match.mean()), "qa_set_f1": float(scored.answer_set_f1.mean()), "proof_f1": float(scored.proof_f1.mean()),
    **{f"{qt}_f1": float(scored[scored.question_type == qt].answer_set_f1.mean()) for qt in ("lesion_presence", "lesion_location", "supporting_evidence")},
    "cf_n": int(len(cf)), "cf_n_paired": int(len(paired)),
    "cf_cited_flip": float(paired.cited_flip.mean()), "cf_control_flip": float(paired.control_flip.astype(bool).mean()),
    "cf_cited_flip_all": float(cf.cited_flip.mean()), "cf_cited_area_frac": float(cf.cited_area_frac.mean()),
}
summary["cf_gap"] = summary["cf_cited_flip"] - summary["cf_control_flip"]
pp = scored[scored.question_type == "lesion_presence"].copy()
pp["lesion_code"] = pp.qa_id.str.split(":").str[2]
bas = []
for l in LES:
    q = pp[pp.lesion_code == l]; gy, py = q.gold_answer.eq("yes"), q.predicted_answer.eq("yes")
    s, sp = (gy & py).sum() / max(gy.sum(), 1), (~gy & ~py).sum() / max((~gy).sum(), 1)
    summary[f"{l}_sens"], summary[f"{l}_spec"] = float(s), float(sp); bas.append((s + sp) / 2)
summary["presence_macro_BA"] = float(np.mean(bas))
summary["localisation"] = loc.groupby("system")[["evidence_precision", "evidence_recall", "pointing_hit", "cited_area_frac"]].mean().to_dict("index")
(OUT / "gradcam_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
