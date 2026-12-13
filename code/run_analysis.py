"""Re-runs the analysis part of DDR_VLM_Evaluation.ipynb (no inference) on the predictions available now.

Only VLMs whose predictions cover every request are included, so a partially finished model never
leaks into the tables. Output goes to results/<out_name> (default: paper_interim).

    python run_analysis.py [out_name]
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("NSXAI_ROOT", str(HERE / "ddr_nsxai"))
os.environ["VLM_KEYS"] = ""  # never run inference here
out_name = sys.argv[1] if len(sys.argv) > 1 else "paper_interim"

nb = json.loads((HERE / "DDR_VLM_Evaluation.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"display": lambda *a, **k: None, "__name__": "__main__"}

exec(cells[0], ns)  # setup
ns["PAPER"] = ns["RESULTS"] / out_name
ns["PAPER"].mkdir(parents=True, exist_ok=True)
for c in cells[1:4]:  # data, scorer/prompts, requests
    exec(c, ns)

requests = ns["requests"]
complete = []
for key in list(ns["MODELS"]):
    path = ns["VLM_DIR"] / key / "predictions.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            done.add((rec["qa_id"], rec["condition"]))
    needed = set(zip(requests.qa_id, requests.condition))
    coverage = len(needed & done) / len(needed)
    print(f"{key}: {coverage:.1%} of requests answered")
    if coverage < 1.0:
        del ns["MODELS"][key]
    else:
        complete.append(key)

for c in cells[5:]:  # scoring, tables, significance, figures, exports (cell 4 = inference, skipped)
    exec(c, ns)
(ns["PAPER"] / "models_included.json").write_text(json.dumps(complete))
m = ns["main"].copy()
m["gold_set"], m["pred_set"] = m.gold_set.map(sorted), m.pred_set.map(sorted)
m[["qa_id", "model", "condition", "question_type", "gold_set", "pred_set", "set_f1", "exact"]].to_json(
    ns["PAPER"] / "scored_sets.jsonl", orient="records", lines=True)
print("models included:", complete, "->", ns["PAPER"])
