"""Loads the definitions of DDR_run.ipynb (data, model, ROI extraction, reasoner, scorer, erasure helpers)
for a trained run without training and without re-running or overwriting any of its test outputs."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent


def load_ns(run_dir: str | Path, **overrides) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "results" / "summary.json").read_text())["config"]
    cfg.update(project_dir=str(run_dir), run_training=False, num_workers=4, **overrides)
    os.environ["NSXAI_OVERRIDES"] = json.dumps(cfg)
    nb = json.loads((HERE / "DDR_run.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ns = {"display": lambda *a, **k: None, "__name__": "__main__"}
    for src in cells:
        if "def load_vlm" in src:
            continue
        if "best_dice, stale" in src:          # training cell: load the checkpoint only
            src = src[: src.index("test_metrics = run_epoch")] + "\nmodel.eval()\n"
        if "qa_predictions, qa_metrics = evaluate_symbolic_qa" in src:
            src = src[: src.index("predicted_test_rois: dict")]
        if "def remove_rois" in src:            # keep erasure helpers, skip the test-set counterfactual run
            src = src[: src.index("cf = image_level_counterfactuals(")]
            src = "\n".join(l for l in src.splitlines() if "symbolic_check" not in l)
        if "def triple_set" in src:
            src = src[: src.index("scored = score_proofs")]
            exec(compile(src, "<nb>", "exec"), ns)
            break
        src = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("show_case(", "plt.show")))
        exec(compile(src, "<nb>", "exec"), ns)
    return ns
