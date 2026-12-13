"""Validation-split evaluation of a trained run (no training, test outputs untouched).

    python eval_val.py <run_dir>          e.g. runs/full_s42  or  ddr_nsxai

Loads <run_dir>/checkpoints/ddr_deeplabv3plus_best.pt, runs the identical ROI + symbolic-QA pipeline on
the validation images and writes <run_dir>/results/val_summary.json and val_qa_predictions.jsonl.
Used to select loss weights without looking at the test split.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
run_dir = Path(sys.argv[1])
cfg_json = json.loads((run_dir / "results" / "summary.json").read_text())["config"]
cfg_json.update(project_dir=str(run_dir), run_training=False, num_workers=4)
os.environ["NSXAI_OVERRIDES"] = json.dumps({k: v for k, v in cfg_json.items()})

nb = json.loads((HERE / "DDR_run.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"display": lambda *a, **k: None, "__name__": "__main__"}
for src in cells:
    if "def remove_rois" in src or "def load_vlm" in src:
        break
    if "best_dice, stale" in src:  # training cell: load checkpoint only, no test evaluation / no writes
        src = src[: src.index("test_metrics = run_epoch")]
        src += 'val_seg = run_epoch(model, loaders["val"], criterion)\n'
    if "test_gold = gold_qa" in src:  # QA cell: keep the definitions only
        src = src[: src.index("test_gold = gold_qa")]
    src = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("show_case(", "plt.show")))
    exec(compile(src, "<nb>", "exec"), ns)

import numpy as np  # noqa: E402

frames, gold_qa = ns["frames"], ns["gold_qa"]
val_gold = gold_qa[gold_qa.image_id.isin(frames["val"].image_id)]
preds, metrics = ns["evaluate_symbolic_qa"](frames["val"], val_gold, ns["predicted_roi_provider"](ns["CFG"].threshold), desc="QA (val)")
perc = preds[preds.question_type.isin(["lesion_presence", "lesion_location", "supporting_evidence"])].copy()
perc["lesion_code"] = perc.qa_id.str.split(":").str[2]
out = {"seg_" + k: v for k, v in ns["val_seg"].items()}
out.update(qa_em=float(perc.exact_match.mean()), qa_set_f1=float(perc.answer_set_f1.mean()))
for qt in ("lesion_presence", "lesion_location", "supporting_evidence"):
    out[f"{qt}_f1"] = float(perc[perc.question_type == qt].answer_set_f1.mean())
pres = perc[perc.question_type == "lesion_presence"]
bas = []
for c in ("MA", "HE", "EX", "SE"):
    p = pres[pres.lesion_code == c]
    g, y = p.gold_answer.eq("yes"), p.predicted_answer.eq("yes")
    sens, spec = (g & y).sum() / max(g.sum(), 1), (~g & ~y).sum() / max((~g).sum(), 1)
    out[f"{c}_sens"], out[f"{c}_spec"] = float(sens), float(spec)
    bas.append((sens + spec) / 2)
out["presence_macro_BA"] = float(np.mean(bas))
res = run_dir / "results"
preds.to_json(res / "val_qa_predictions.jsonl", orient="records", lines=True)
(res / "val_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
