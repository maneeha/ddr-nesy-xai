"""Generates DDR_VLM_Evaluation.ipynb (VLM baselines + paper-ready tables)."""
import json

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# DDR ROI-Grounded Neuro-Symbolic Explainability — VLM Evaluation and Paper Tables

Companion to `DDR_ROI_Grounded_NeuroSymbolic_Explainability.ipynb`. That notebook trains the lesion segmenter, builds gold QA/proofs and saves the predicted test ROIs; this notebook

1. evaluates **two vision-language models from different families** — Qwen3-VL-8B-Instruct and InternVL3.5-8B — on the same deterministic test questions;
2. compares them with the neuro-symbolic pipeline under matched conditions;
3. measures whether VLMs actually use the evidence they are given (evidence counterfactuals) and whether their citations are grounded;
4. exports paper-ready tables (CSV + LaTeX), figures (PNG + PDF), significance tests and a results summary.

**Conditions per VLM**

| Condition | Image | Evidence given to the VLM |
|---|---|---|
| `direct` | ✓ | none |
| `grounded_pred` | ✓ | ROIs predicted by our segmenter (the deployable neuro-symbolic setting) |
| `grounded_gold` | ✓ | ROIs from expert masks (oracle upper bound) |
| `evidence_only` | ✗ | ROIs predicted by our segmenter (text only — isolates the value of the image) |

Gold answers come from expert masks via declared rules, never from a language model. `dataset_grade` questions are excluded because they only read the dataset label back.""")

code("""import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.stats import binomtest
from tqdm.auto import tqdm

ROOT = Path(os.environ.get("NSXAI_ROOT", "./ddr_nsxai")).resolve()
ARTIFACTS, RESULTS = ROOT / "artifacts", ROOT / "results"
DATA_ROOT = ROOT / "data" / "DDR-dataset"
VLM_DIR, PAPER = RESULTS / "vlm", RESULTS / os.environ.get("VLM_PAPER_DIR", "paper")
for d in (VLM_DIR, PAPER):
    d.mkdir(parents=True, exist_ok=True)

MODELS = {
    "qwen3vl_8b": {"hf_id": "Qwen/Qwen3-VL-8B-Instruct", "label": "Qwen3-VL-8B"},
    "internvl35_8b": {"hf_id": "OpenGVLab/InternVL3_5-8B-HF", "label": "InternVL3.5-8B"},
}
if os.environ.get("VLM_EXTRA_MEDICAL"):  # medical-domain comparison model (kept out of the main paper tables)
    MODELS["lingshu_7b"] = {"hf_id": "lingshu-medical-mllm/Lingshu-7B", "label": "Lingshu-7B (medical)"}
    MODELS["llavamed_7b"] = {"hf_id": "chaoyinshe/llava-med-v1.5-mistral-7b-hf", "label": "LLaVA-Med-v1.5-7B (medical)"}
RUN_MODELS = [m for m in os.environ.get("VLM_KEYS", ",".join(MODELS)).split(",") if m]
CONDITIONS = ["direct", "grounded_pred", "grounded_gold", "evidence_only"]
CF_CONDITIONS = ["cf_cited_removed", "cf_control_removed"]
MAX_SIDE = int(os.environ.get("VLM_MAX_SIDE", 896))
BATCH_SIZE = int(os.environ.get("VLM_BATCH", 8))
LIMIT_IMAGES = int(os.environ.get("VLM_LIMIT_IMAGES", 0))      # smoke tests only; 0 = full test set
LIMIT_PER_TYPE = int(os.environ.get("VLM_LIMIT_PER_TYPE", 0))  # smoke tests only
MAX_ROIS_PER_LESION = 10
N_BOOT = 2000
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print({"root": str(ROOT), "models": RUN_MODELS, "device": DEVICE, "max_side": MAX_SIDE, "batch": BATCH_SIZE})""")

md("## 1. Load test questions, gold ROIs and predicted ROIs")

code("""LESION_CODES = ("MA", "HE", "EX", "SE")
LESION_NAMES = {"MA": "microaneurysm", "HE": "haemorrhage", "EX": "hard exudate", "SE": "soft exudate"}
SECTORS = [f"{y}-{x}" for y in ("superior", "middle", "inferior") for x in ("nasal/left", "central", "temporal/right")]
PERCEPTUAL = ["lesion_presence", "lesion_location", "supporting_evidence"]
QTYPE_LABEL = {"lesion_presence": "Presence", "lesion_location": "Location", "supporting_evidence": "Evidence"}
EMPTY_ANSWERS = {"lesion_location": "not present", "supporting_evidence": "no annotated lesion evidence"}

gold_qa = pd.read_json(ARTIFACTS / "ddr_gold_qa_proofs.jsonl", lines=True)
gold_rois = json.loads((ARTIFACTS / "ddr_gold_rois.json").read_text())
pred_rois = json.loads((ARTIFACTS / "ddr_predicted_test_rois.json").read_text())
test_ids = sorted(pred_rois)
if LIMIT_IMAGES:
    test_ids = test_ids[:LIMIT_IMAGES]
items = gold_qa[gold_qa.image_id.isin(test_ids) & gold_qa.question_type.isin(PERCEPTUAL)].reset_index(drop=True)
if LIMIT_PER_TYPE:
    items = items.groupby("question_type", group_keys=False).head(LIMIT_PER_TYPE).reset_index(drop=True)
image_paths = {p.stem.lower(): p for p in (DATA_ROOT / "lesion_segmentation" / "images" / "test").iterdir()}
missing = [i for i in test_ids if i not in image_paths]
assert not missing, missing[:5]
print(f"{len(test_ids)} test images, {len(items)} perceptual questions")
print(items.question_type.value_counts().to_dict())""")

md("""## 2. Answer normalisation and prompts

VLM answers are mapped onto the same closed vocabulary as the gold answers (yes/no; the nine image sectors; the four lesion names). Answers are compared as **sets** — exact match means set equality, and set F1 gives partial credit for list-valued answers. The same scorer is applied to the symbolic pipeline.""")

code("""def norm(text) -> str:
    text = str(text).lower().replace("hemorrhage", "haemorrhage").replace("microaneurism", "microaneurysm")
    text = re.sub(r"\\s*-\\s*", "-", text)
    text = re.sub(r"\\s*/\\s*", "/", text)
    return re.sub(r"\\s+", " ", text).strip()

def answer_set(text, qtype: str) -> tuple[frozenset, bool]:
    \"\"\"Returns (answer set, valid). Presence -> {'yes'} / {'no'}.\"\"\"
    t = norm(text)
    if qtype == "lesion_presence":
        m = re.match(r"^\\W*(yes|no)\\b", t)
        if m:
            return frozenset([m.group(1)]), True
        has_yes, has_no = bool(re.search(r"\\byes\\b", t)), bool(re.search(r"\\bno\\b", t))
        if has_yes != has_no:
            return frozenset(["yes" if has_yes else "no"]), True
        return frozenset(), False
    vocab = SECTORS if qtype == "lesion_location" else list(LESION_NAMES.values())
    if qtype == "lesion_location":
        # tolerate the model dropping the '/left' or '/right' qualifier
        found = {s for s in SECTORS if s in t or s.split("/")[0] in t.replace("temporal/right", "temporal").replace("nasal/left", "nasal")}
    else:
        found = {v for v in vocab if v in t}
    if found:
        return frozenset(found), True
    empty_markers = (EMPTY_ANSWERS[qtype], "none", "not present", "no lesion", "no annotated")
    return frozenset(), any(m in t for m in empty_markers)

def set_f1(g: frozenset, p: frozenset) -> float:
    if not g and not p:
        return 1.0
    tp = len(g & p)
    return 0.0 if tp == 0 else 2 * tp / (len(g) + len(p))

def evidence_block(rois: list[dict]) -> str:
    if not rois:
        return "Detected lesion ROIs: none. No lesion region passed the detection threshold."
    by_lesion = defaultdict(list)
    for r in rois:
        by_lesion[r["lesion_code"]].append(r)
    lines = ["Detected lesion summary:"]
    for code_ in LESION_CODES:
        group = by_lesion.get(code_, [])
        if group:
            sectors = ", ".join(sorted({r["location"] for r in group}))
            lines.append(f"- {LESION_NAMES[code_]}: {len(group)} ROI(s); sectors: {sectors}")
        else:
            lines.append(f"- {LESION_NAMES[code_]}: none detected")
    lines.append(f"Largest ROIs (up to {MAX_ROIS_PER_LESION} per lesion type):")
    for code_ in LESION_CODES:
        for r in sorted(by_lesion.get(code_, []), key=lambda r: -r["area_pixels"])[:MAX_ROIS_PER_LESION]:
            lines.append(f"- {r['roi_id']}: depicts {r['lesion']}; located_in {r['location']}; area_pixels {r['area_pixels']}")
    return "\\n".join(lines)

def listed_roi_ids(rois: list[dict]) -> set[str]:
    by_lesion = defaultdict(list)
    for r in rois:
        by_lesion[r["lesion_code"]].append(r)
    return {r["roi_id"] for g in by_lesion.values() for r in sorted(g, key=lambda r: -r["area_pixels"])[:MAX_ROIS_PER_LESION]}

GRID_NOTE = ("Image sectors form a 3x3 grid over the image: rows superior (top), middle, inferior (bottom); "
             "columns nasal/left (left third), central, temporal/right (right third). ")

def answer_instruction(qtype: str) -> str:
    if qtype == "lesion_presence":
        return 'The "answer" must be exactly "yes" or "no".'
    if qtype == "lesion_location":
        return (GRID_NOTE + 'The "answer" must be a comma-separated list of sectors chosen only from: '
                + ", ".join(SECTORS) + '; or exactly "not present".')
    return ('The "answer" must be a comma-separated list chosen only from: microaneurysm, haemorrhage, '
            'hard exudate, soft exudate; or exactly "no annotated lesion evidence".')

SYSTEM_PROMPT = ("You are assisting a research study on diabetic-retinopathy lesions in colour fundus photographs. "
                 "Reply with a single JSON object and nothing else.")

def build_prompt(item, condition: str, rois: list[dict] | None) -> str:
    parts = []
    if condition == "evidence_only":
        parts.append("No image is available. Answer only from the lesion evidence below, produced by a lesion-segmentation model.")
    elif condition != "direct":
        parts.append("Lesion evidence produced by a lesion-segmentation model for this image is given below. Use it together with the image.")
    if rois is not None:
        parts.append(evidence_block(rois))
    parts.append("Question: " + item.question)
    parts.append(answer_instruction(item.question_type))
    if condition == "direct":
        parts.append('Return JSON: {"answer": "...", "cited_roi_ids": []}')
    else:
        parts.append('Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. '
                     "Cite only ROI ids listed above; never invent one.")
    return "\\n\\n".join(parts)

def parse_output(text: str) -> dict:
    match = re.search(r"\\{.*\\}", text, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            cited = obj.get("cited_roi_ids", []) or []
            if not isinstance(cited, list):
                cited = [cited]
            cited = [str(c).strip().strip(":.,;") for c in cited]  # tolerate trailing punctuation on ids
            return {"answer_text": str(obj.get("answer", "")), "cited_roi_ids": [c for c in cited if c], "json_ok": True}
        except json.JSONDecodeError:
            pass
    # Salvage output truncated at max_new_tokens (typically a long citation list): keep the complete
    # "answer" string and every fully emitted ROI id.
    answer = re.search(r'"answer"\\s*:\\s*"([^"]*)"', text)
    if answer:
        cited = re.findall(r'"([^"\\s]+:(?:MA|HE|EX|SE):\\d+)"', text[answer.end():])
        return {"answer_text": answer.group(1), "cited_roi_ids": cited, "json_ok": False}
    return {"answer_text": text.strip(), "cited_roi_ids": [], "json_ok": False}

example = items.iloc[0]
print(build_prompt(example, "grounded_pred", pred_rois[example.image_id])[:1500])""")

md("""## 3. Build the evaluation requests

Evidence counterfactuals (grounded_pred only): for every presence question where the segmenter found the lesion, we (a) remove all ROIs of that lesion type from the evidence and (b) remove the same number of ROIs of *other* lesion types. A model that uses the evidence should flip `yes → no` under (a) but not (b).""")

code("""def roi_subset(image_id: str, source: str) -> list[dict]:
    return (pred_rois if source == "pred" else gold_rois)[image_id]

requests = []
rng = np.random.default_rng(SEED)
for item in items.itertuples(index=False):
    for condition in CONDITIONS:
        rois = None if condition == "direct" else roi_subset(item.image_id, "gold" if condition == "grounded_gold" else "pred")
        requests.append({"qa_id": item.qa_id, "condition": condition, "image_id": item.image_id,
                         "use_image": condition != "evidence_only",
                         "prompt": build_prompt(item, condition, rois),
                         "provided_roi_ids": sorted(listed_roi_ids(rois)) if rois is not None else []})
    if item.question_type == "lesion_presence":
        rois = pred_rois[item.image_id]
        cited = [r for r in rois if r["lesion_code"] == item.lesion_code]
        others = [r for r in rois if r["lesion_code"] != item.lesion_code]
        if cited:
            kept = [r for r in rois if r["lesion_code"] != item.lesion_code]
            requests.append({"qa_id": item.qa_id, "condition": "cf_cited_removed", "image_id": item.image_id, "use_image": True,
                             "prompt": build_prompt(item, "grounded_pred", kept), "provided_roi_ids": sorted(listed_roi_ids(kept))})
            if len(others) >= len(cited):
                drop = {others[i]["roi_id"] for i in rng.choice(len(others), size=len(cited), replace=False)}
                kept = [r for r in rois if r["roi_id"] not in drop]
                requests.append({"qa_id": item.qa_id, "condition": "cf_control_removed", "image_id": item.image_id, "use_image": True,
                                 "prompt": build_prompt(item, "grounded_pred", kept), "provided_roi_ids": sorted(listed_roi_ids(kept))})
requests = pd.DataFrame(requests)
print(requests.condition.value_counts().to_dict())""")

md("""## 4. VLM inference

Greedy decoding, bf16, images resized to a maximum side of 896 px. Predictions are appended to `results/vlm/<model>/predictions.jsonl` as they are produced, so an interrupted job resumes where it stopped.""")

code("""def load_image(image_id: str) -> Image.Image:
    image = Image.open(image_paths[image_id]).convert("RGB")
    scale = MAX_SIDE / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    return image

def load_vlm(hf_id: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(hf_id)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        hf_id, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32, device_map=DEVICE)
    model.eval()
    return model, processor

@torch.inference_mode()
def generate_batch(model, processor, batch: list[dict], images: dict) -> list[str]:
    conversations = []
    for req in batch:
        content = ([{"type": "image", "image": images[req["image_id"]]}] if req["use_image"] else []) + [{"type": "text", "text": req["prompt"]}]
        conversations.append([
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ])
    inputs = processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=192, do_sample=False, temperature=None, top_p=None, top_k=None)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def run_model(key: str) -> None:
    out_dir = VLM_DIR / key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "predictions.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            rec = json.loads(line)
            done.add((rec["qa_id"], rec["condition"]))
    todo = requests[[(q, c) not in done for q, c in zip(requests.qa_id, requests.condition)]]
    print(f"{key}: {len(done)} done, {len(todo)} to run")
    if todo.empty:
        return
    model, processor = load_vlm(MODELS[key]["hf_id"])
    # text-only and image requests are batched separately; image requests grouped by image for cache locality
    todo = todo.sort_values(["use_image", "image_id", "condition"]).to_dict("records")
    start = time.time()
    with out_path.open("a") as fh:
        for i in tqdm(range(0, len(todo), BATCH_SIZE), desc=key):
            batch = todo[i:i + BATCH_SIZE]
            if len({b["use_image"] for b in batch}) > 1:  # never mix text-only and image prompts in one batch
                groups = [[b for b in batch if b["use_image"]], [b for b in batch if not b["use_image"]]]
            else:
                groups = [batch]
            for group in groups:
                images = {b["image_id"]: load_image(b["image_id"]) for b in group if b["use_image"]}
                try:
                    texts = generate_batch(model, processor, group, images)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    texts = [generate_batch(model, processor, [b], images)[0] for b in group]
                for req, text in zip(group, texts):
                    fh.write(json.dumps({"qa_id": req["qa_id"], "condition": req["condition"], "raw": text,
                                         **parse_output(text)}) + "\\n")
                fh.flush()
    print(f"{key}: {len(todo)} generations in {(time.time() - start) / 60:.1f} min")
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

for key in RUN_MODELS:
    run_model(key)""")

md("## 5. Scoring")

code("""gold_sets = {r.qa_id: answer_set(r.answer, r.question_type)[0] for r in items.itertuples(index=False)}
item_meta = items.set_index("qa_id")[["image_id", "question_type", "lesion_code", "evidence_roi_ids"]]
roi_lesion = {r["roi_id"]: r["lesion_code"] for src in (pred_rois, gold_rois) for rois in src.values() for r in rois}
req_index = requests.set_index(["qa_id", "condition"])

def score_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.join(item_meta, on="qa_id")
    parsed = [answer_set(a, q) for a, q in zip(df.answer_text, df.question_type)]
    df["pred_set"] = [p for p, _ in parsed]
    df["answer_valid"] = [v for _, v in parsed]
    df["gold_set"] = df.qa_id.map(gold_sets)
    df["exact"] = (df.pred_set == df.gold_set).astype(float)
    df["set_f1"] = [set_f1(g, p) for g, p in zip(df.gold_set, df.pred_set)]
    return df

systems = []
# Neuro-symbolic pipeline (predicted masks) from the main notebook
sym = pd.read_json(RESULTS / "qa_predictions_with_proof_scores.jsonl", lines=True)
sym = sym[sym.qa_id.isin(items.qa_id)].rename(columns={"predicted_answer": "answer_text"})
sym = score_rows(sym[["qa_id", "answer_text", "predicted_roi_ids", "proof_f1"]].assign(
    json_ok=True, cited_roi_ids=sym.predicted_roi_ids, condition="symbolic"))
sym["system"], sym["model"] = "Neuro-symbolic (ours)", "symbolic"
systems.append(sym)

for key in MODELS:
    path = VLM_DIR / key / "predictions.jsonl"
    if not path.exists():
        print("missing predictions for", key)
        continue
    df = pd.read_json(path, lines=True).drop_duplicates(["qa_id", "condition"], keep="last")
    df = df[df.qa_id.isin(items.qa_id)]
    reparsed = pd.DataFrame([parse_output(t) for t in df.raw], index=df.index)  # re-parse with the current parser
    df[["answer_text", "cited_roi_ids", "json_ok"]] = reparsed[["answer_text", "cited_roi_ids", "json_ok"]]
    df = score_rows(df)
    df["model"] = key
    df["system"] = MODELS[key]["label"] + " / " + df.condition
    systems.append(df)
scored = pd.concat(systems, ignore_index=True)
main = scored[~scored.condition.isin(CF_CONDITIONS)].copy()
main.drop(columns=["gold_set", "pred_set"]).to_json(PAPER / "all_scored_predictions.jsonl", orient="records", lines=True)
print(main.groupby("system")[["exact", "set_f1", "answer_valid", "json_ok"]].mean().round(3))""")

md("""## 6. Main results with image-level bootstrap confidence intervals

Resampling unit = image (all questions of an image are resampled together).""")

code("""def boot_ci(df: pd.DataFrame, col: str, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    per_image = df.groupby("image_id")[col].agg(["sum", "count"])
    s, c = per_image["sum"].to_numpy(float), per_image["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))

def fmt(ci) -> str:
    return f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"

COND_LABEL = {"symbolic": "segmenter + symbolic reasoner", "direct": "image only",
              "grounded_pred": "image + predicted ROIs", "grounded_gold": "image + gold ROIs (oracle)",
              "evidence_only": "predicted ROIs only (no image)"}
ORDER = [("symbolic", "symbolic")] + [(k, c) for k in MODELS for c in CONDITIONS]

rows, rows_num = [], []
for model_key, cond in ORDER:
    df = main[(main.model == model_key) & (main.condition == cond)]
    if df.empty:
        continue
    name = "Neuro-symbolic (ours)" if model_key == "symbolic" else MODELS[model_key]["label"]
    row = {"System": name, "Input": COND_LABEL[cond]}
    num = {"model": model_key, "condition": cond, "n_questions": len(df)}
    for q in PERCEPTUAL:
        sub = df[df.question_type == q]
        ci_em, ci_f1 = boot_ci(sub, "exact"), boot_ci(sub, "set_f1")
        row[f"{QTYPE_LABEL[q]} EM"] = fmt(ci_em)
        row[f"{QTYPE_LABEL[q]} F1"] = fmt(ci_f1)
        num.update({f"{q}_em": ci_em[0], f"{q}_em_lo": ci_em[1], f"{q}_em_hi": ci_em[2],
                    f"{q}_f1": ci_f1[0], f"{q}_f1_lo": ci_f1[1], f"{q}_f1_hi": ci_f1[2]})
    ci_all_em, ci_all_f1 = boot_ci(df, "exact"), boot_ci(df, "set_f1")
    row["Overall EM"], row["Overall F1"] = fmt(ci_all_em), fmt(ci_all_f1)
    num.update({"overall_em": ci_all_em[0], "overall_em_lo": ci_all_em[1], "overall_em_hi": ci_all_em[2],
                "overall_f1": ci_all_f1[0], "overall_f1_lo": ci_all_f1[1], "overall_f1_hi": ci_all_f1[2],
                "valid_answer_rate": float(df.answer_valid.mean()), "json_parse_rate": float(df.json_ok.mean())})
    rows.append(row)
    rows_num.append(num)
table_main = pd.DataFrame(rows)
table_main_num = pd.DataFrame(rows_num)
table_main.to_csv(PAPER / "table1_main_qa.csv", index=False)
table_main_num.to_csv(PAPER / "table1_main_qa_numeric.csv", index=False)
table_main""")

md("## 7. Lesion presence: sensitivity, specificity and balanced accuracy per lesion")

code("""def binary_metrics(df: pd.DataFrame) -> dict:
    g = df.gold_set.map(lambda s: "yes" in s)
    p = df.pred_set.map(lambda s: "yes" in s)
    tp, tn = int((g & p).sum()), int((~g & ~p).sum())
    fp, fn = int((~g & p).sum()), int((g & ~p).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"sens": sens, "spec": spec, "bal_acc": np.nanmean([sens, spec]), "n_pos": tp + fn, "n_neg": tn + fp}

pres_rows = []
presence = main[main.question_type == "lesion_presence"]
for model_key, cond in ORDER:
    df = presence[(presence.model == model_key) & (presence.condition == cond)]
    if df.empty:
        continue
    name = "Neuro-symbolic (ours)" if model_key == "symbolic" else f"{MODELS[model_key]['label']} ({COND_LABEL[cond]})"
    row = {"System": name}
    for code_ in LESION_CODES:
        m = binary_metrics(df[df.lesion_code == code_])
        row[f"{code_} Sens"], row[f"{code_} Spec"], row[f"{code_} BA"] = m["sens"], m["spec"], m["bal_acc"]
    row["Macro BA"] = np.nanmean([row[f"{c} BA"] for c in LESION_CODES])
    pres_rows.append(row)
table_presence = pd.DataFrame(pres_rows)
table_presence.to_csv(PAPER / "table2_presence_per_lesion.csv", index=False)
prevalence = {c: binary_metrics(presence[(presence.model == "symbolic") & (presence.lesion_code == c)]) for c in LESION_CODES}
print("Positives/negatives per lesion:", {c: (v["n_pos"], v["n_neg"]) for c, v in prevalence.items()})
table_presence.round(3)""")

md("""## 8. Grounding quality of citations

* **Hallucinated-citation rate** — cited ROI ids that were *not* in the evidence given to the model.
* **Lesion-consistent citation rate** — for lesion-specific questions, cited ROIs that depict the asked lesion.
* **Citation recall** — for positive lesion-specific questions, fraction of the listed ROIs of that lesion that were cited.
* For the neuro-symbolic system citations come from the reasoner and are valid by construction; its **proof F1** against the gold proof is reported instead.""")

code("""def citation_stats(df: pd.DataFrame, condition: str) -> dict:
    halluc, total, consistent, lesion_total, recalls = 0, 0, 0, 0, []
    for r in df.itertuples(index=False):
        cited = list(dict.fromkeys(r.cited_roi_ids or []))
        provided = set(req_index.loc[(r.qa_id, condition), "provided_roi_ids"]) if condition != "symbolic" else set(cited)
        total += len(cited)
        halluc += sum(c not in provided for c in cited)
        if r.question_type in ("lesion_presence", "lesion_location") and cited:
            lesion_total += len(cited)
            consistent += sum(roi_lesion.get(c) == r.lesion_code for c in cited)
        positive = (r.gold_set == frozenset(["yes"])) if r.question_type == "lesion_presence" else bool(r.gold_set)
        if r.question_type in ("lesion_presence", "lesion_location") and positive:
            relevant = {p for p in provided if roi_lesion.get(p) == r.lesion_code}
            if relevant:
                recalls.append(len(relevant & set(cited)) / len(relevant))
    return {"citations_per_answer": total / max(len(df), 1),
            "hallucinated_citation_rate": halluc / total if total else np.nan,
            "lesion_consistent_citation_rate": consistent / lesion_total if lesion_total else np.nan,
            "citation_recall": float(np.mean(recalls)) if recalls else np.nan}

ground_rows = []
for model_key, cond in ORDER:
    if cond == "direct":
        continue
    df = main[(main.model == model_key) & (main.condition == cond)]
    if df.empty:
        continue
    name = "Neuro-symbolic (ours)" if model_key == "symbolic" else f"{MODELS[model_key]['label']} ({COND_LABEL[cond]})"
    row = {"System": name, **citation_stats(df, cond)}
    if model_key == "symbolic":
        row["proof_f1"] = float(df.proof_f1.mean())
        row["hallucinated_citation_rate"] = 0.0
    ground_rows.append(row)
table_grounding = pd.DataFrame(ground_rows)
table_grounding.to_csv(PAPER / "table3_grounding.csv", index=False)
table_grounding.round(3)""")

md("""## 9. Faithfulness: does the answer depend on the cited evidence?

* **Neuro-symbolic:** image-level intervention from the main notebook — cited lesion pixels are erased by inpainting and the image is re-segmented; equal-area lesion-free regions are erased as control.
* **VLMs:** evidence intervention — ROIs of the asked lesion are removed from the evidence vs. an equal number of other-lesion ROIs. Measured on presence questions where the factual grounded answer was `yes`.""")

code("""cf_main = json.loads((RESULTS / "summary.json").read_text())["counterfactual"]
faith_rows = [{"System": "Neuro-symbolic (ours)", "Intervention": "erase lesion pixels in image",
               "Cited removal flip": cf_main["cited_evidence_flip_rate"],
               "Control removal flip": cf_main["irrelevant_evidence_flip_rate"],
               "Gap": cf_main["faithfulness_gap"],
               "Gap 95% CI": f"[{cf_main['faithfulness_gap_95ci_low']:.3f}, {cf_main['faithfulness_gap_95ci_high']:.3f}]",
               "n": cf_main["n_paired_cases"]}]
for key in MODELS:
    df = scored[scored.model == key]
    if df.empty:
        continue
    fact = df[df.condition == "grounded_pred"].set_index("qa_id").pred_set
    cited = df[df.condition == "cf_cited_removed"].set_index("qa_id").pred_set
    ctrl = df[df.condition == "cf_control_removed"].set_index("qa_id").pred_set
    ids = [q for q in ctrl.index if q in cited.index and q in fact.index and fact[q] == frozenset(["yes"])]
    if not ids:
        continue
    cited_flip = np.array([cited[q] != fact[q] for q in ids], float)
    ctrl_flip = np.array([ctrl[q] != fact[q] for q in ids], float)
    image_of = item_meta.loc[ids, "image_id"].to_numpy()
    diffs = pd.Series(cited_flip - ctrl_flip).groupby(image_of).agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diffs), size=(N_BOOT, len(diffs)))
    boots = diffs["sum"].to_numpy()[idx].sum(1) / diffs["count"].to_numpy()[idx].sum(1)
    faith_rows.append({"System": MODELS[key]["label"] + " (image + predicted ROIs)", "Intervention": "remove ROIs from evidence",
                       "Cited removal flip": cited_flip.mean(), "Control removal flip": ctrl_flip.mean(),
                       "Gap": cited_flip.mean() - ctrl_flip.mean(),
                       "Gap 95% CI": f"[{np.quantile(boots, .025):.3f}, {np.quantile(boots, .975):.3f}]", "n": len(ids)})
table_faith = pd.DataFrame(faith_rows)
table_faith.to_csv(PAPER / "table4_faithfulness.csv", index=False)
table_faith.round(3)""")

md("""## 10. Paired significance tests

For each comparison on identical questions: difference in set F1 with a **paired image-level bootstrap 95% CI**, plus an exact **McNemar test** on per-question exact match. p-values are Holm-corrected across all comparisons.""")

code("""def paired(a_key, a_cond, b_key, b_cond, label):
    a = main[(main.model == a_key) & (main.condition == a_cond)].set_index("qa_id")
    b = main[(main.model == b_key) & (main.condition == b_cond)].set_index("qa_id")
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return None
    a, b = a.loc[common], b.loc[common]
    diff = pd.DataFrame({"image_id": a.image_id, "d": a.set_f1 - b.set_f1})
    per = diff.groupby("image_id").d.agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(per), size=(N_BOOT, len(per)))
    boots = per["sum"].to_numpy()[idx].sum(1) / per["count"].to_numpy()[idx].sum(1)
    n01 = int(((a.exact == 1) & (b.exact == 0)).sum())
    n10 = int(((a.exact == 0) & (b.exact == 1)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"Comparison": label, "n": len(common), "ΔF1 (A−B)": float(diff.d.mean()),
            "ΔF1 95% CI": f"[{np.quantile(boots, .025):.3f}, {np.quantile(boots, .975):.3f}]",
            "A right / B wrong": n01, "A wrong / B right": n10, "McNemar p": p}

tests = []
for key in MODELS:
    L = MODELS[key]["label"]
    tests += [
        paired("symbolic", "symbolic", key, "direct", f"Neuro-symbolic vs {L} image only"),
        paired("symbolic", "symbolic", key, "grounded_pred", f"Neuro-symbolic vs {L} image + predicted ROIs"),
        paired(key, "grounded_pred", key, "direct", f"{L}: + predicted ROIs vs image only"),
        paired(key, "grounded_pred", key, "evidence_only", f"{L}: image + ROIs vs ROIs only"),
        paired(key, "grounded_gold", key, "grounded_pred", f"{L}: gold ROIs vs predicted ROIs"),
    ]
keys = [k for k in MODELS if (main.model == k).any()]
if len(keys) == 2:
    tests += [paired(keys[0], c, keys[1], c, f"{MODELS[keys[0]]['label']} vs {MODELS[keys[1]]['label']} ({c})") for c in CONDITIONS]
table_sig = pd.DataFrame([t for t in tests if t])
if not table_sig.empty:
    order = np.argsort(table_sig["McNemar p"].to_numpy())
    m = len(order)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * table_sig["McNemar p"].iloc[i]))
        adjusted[i] = running
    table_sig["Holm p"] = adjusted
table_sig.to_csv(PAPER / "table5_significance.csv", index=False)
table_sig.round(4)""")

md("## 11. Segmentation and pipeline ablation tables (from the main notebook)")

code("""summary_main = json.loads((RESULTS / "summary.json").read_text())
seg = summary_main["segmentation"]
table_seg = pd.DataFrame([{"Lesion": LESION_NAMES[c], "Dice": seg[f"dice_{c}"], "IoU": seg[f"iou_{c}"]} for c in LESION_CODES]
                         + [{"Lesion": "Macro average", "Dice": seg["macro_dice"], "IoU": seg["macro_iou"]}])
table_seg.to_csv(PAPER / "table0_segmentation.csv", index=False)
abl = pd.DataFrame(summary_main["ablations"])
table_ablation = abl[["system", "macro_dice", "qa_exact_match_perceptual", "qa_set_f1_perceptual", "proof_f1_perceptual"]].rename(columns={
    "system": "Pipeline variant", "macro_dice": "Macro Dice", "qa_exact_match_perceptual": "QA EM",
    "qa_set_f1_perceptual": "QA set F1", "proof_f1_perceptual": "Proof F1"})
table_ablation.to_csv(PAPER / "table6_pipeline_ablation.csv", index=False)
print("Training: best epoch", summary_main.get("best_epoch"), "of", summary_main.get("training_epochs_run"))
display(table_seg.round(3)); display(table_ablation.round(3))""")

md("## 12. Figures")

code("""COLORS = {"symbolic": "#156082", "direct": "#A6A6A6", "grounded_pred": "#E97132", "grounded_gold": "#7F6000", "evidence_only": "#8FB8CC"}
plot_rows = table_main_num.copy()
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
for ax, q in zip(axes, PERCEPTUAL):
    labels, vals, lo, hi, cols = [], [], [], [], []
    for r in plot_rows.itertuples(index=False):
        labels.append("Neuro-symbolic" if r.model == "symbolic" else f"{MODELS[r.model]['label']}\\n{r.condition}")
        v = getattr(r, f"{q}_f1")
        vals.append(v); lo.append(v - getattr(r, f"{q}_f1_lo")); hi.append(getattr(r, f"{q}_f1_hi") - v)
        cols.append(COLORS[r.condition])
    x = np.arange(len(vals))
    ax.bar(x, vals, color=cols, yerr=[lo, hi], capsize=3, edgecolor="none")
    ax.set_xticks(x, labels, rotation=70, fontsize=7)
    ax.set_title(f"{QTYPE_LABEL[q]} questions"); ax.set_ylim(0, 1)
axes[0].set_ylabel("Answer set F1 (95% image-bootstrap CI)")
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in COLORS]
fig.legend(handles, [COND_LABEL[c] for c in COLORS], loc="upper center", ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ("png", "pdf"):
    fig.savefig(PAPER / f"fig1_qa_comparison.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(table_faith))
ax.bar(x - 0.18, table_faith["Cited removal flip"], 0.36, label="remove cited evidence", color="#156082")
ax.bar(x + 0.18, table_faith["Control removal flip"], 0.36, label="remove equal-size control", color="#A6A6A6")
ax.set_xticks(x, [s.replace(" (", "\\n(") for s in table_faith.System], fontsize=8)
ax.set_ylabel("Answer flip rate"); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8)
ax.set_title("Counterfactual faithfulness")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(PAPER / f"fig2_faithfulness.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(table_seg.Lesion, table_seg.Dice, color=["#5DA6BF"] * 4 + ["#156082"])
ax.set_ylim(0, 1); ax.set_ylabel("Dice"); ax.set_title("Lesion segmentation (DDR test)")
plt.setp(ax.get_xticklabels(), rotation=20, fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(PAPER / f"fig3_segmentation.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
print(sorted(p.name for p in PAPER.glob("fig*")))""")

code("""# Qualitative examples: predicted ROIs on the image plus answers of every system for one question
LESION_RGB = {"MA": (0, 255, 0), "HE": (255, 0, 0), "EX": (255, 215, 0), "SE": (0, 255, 255)}

def pick_examples(n: int = 2) -> list[str]:
    ev = main[(main.question_type == "supporting_evidence") & (main.model == "symbolic")]
    rich = ev[ev.gold_set.map(len) >= 3].qa_id.tolist()
    return rich[:n] or ev.qa_id.tolist()[:n]

examples = pick_examples()
fig, axes = plt.subplots(len(examples), 2, figsize=(14, 6 * len(examples)), gridspec_kw={"width_ratios": [1, 1.1]}, squeeze=False)
for row_axes, qa_id in zip(axes, examples):
    meta = item_meta.loc[qa_id]
    image = Image.open(image_paths[meta.image_id]).convert("RGB")
    draw = ImageDraw.Draw(image)
    for r in pred_rois[meta.image_id]:
        x, y, w, h = r["bbox_xywh"]
        pad = 6
        draw.rectangle([x - pad, y - pad, x + w + pad, y + h + pad], outline=LESION_RGB[r["lesion_code"]], width=4)
    row_axes[0].imshow(image); row_axes[0].axis("off")
    row_axes[0].set_title(f"{meta.image_id}: predicted ROIs (MA green, HE red, EX gold, SE cyan)", fontsize=9)
    q = items.set_index("qa_id").loc[qa_id]
    lines = [f"Q: {q.question}", f"Gold: {q.answer}", ""]
    for model_key, cond in ORDER:
        hit = main[(main.qa_id == qa_id) & (main.model == model_key) & (main.condition == cond)]
        if hit.empty:
            continue
        name = "Neuro-symbolic" if model_key == "symbolic" else f"{MODELS[model_key]['label']} [{cond}]"
        ans = ", ".join(sorted(hit.iloc[0].pred_set)) or "(none)"
        lines.append(f"{name}: {ans}  (F1={hit.iloc[0].set_f1:.2f})")
    row_axes[1].axis("off")
    row_axes[1].text(0, 1, "\\n".join(lines), va="top", ha="left", fontsize=9, family="monospace", wrap=True)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(PAPER / f"fig4_qualitative.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)""")

md("## 13. LaTeX tables, workbook and results summary")

code("""def to_tex(df: pd.DataFrame, name: str, caption: str, label: str) -> None:
    tex = df.to_latex(index=False, float_format="%.3f", caption=caption, label=label, escape=True)
    (PAPER / f"{name}.tex").write_text(tex)

to_tex(table_seg, "table0_segmentation", "Lesion segmentation on the DDR test split (DeepLabV3+, EfficientNet-B3).", "tab:seg")
to_tex(table_main, "table1_main_qa", "Question answering on DDR test images. Exact match (EM) and answer-set F1 with 95\\\\% image-level bootstrap CIs.", "tab:qa")
to_tex(table_presence, "table2_presence_per_lesion", "Lesion-presence sensitivity, specificity and balanced accuracy (BA) per lesion type.", "tab:presence")
to_tex(table_grounding, "table3_grounding", "Grounding of cited evidence.", "tab:grounding")
to_tex(table_faith, "table4_faithfulness", "Counterfactual faithfulness: answer flip rates after removing cited vs.\\\\ equal-size control evidence.", "tab:faith")
if not table_sig.empty:
    to_tex(table_sig, "table5_significance", "Paired comparisons: set-F1 difference with paired image-level bootstrap CI and exact McNemar test on EM (Holm-corrected).", "tab:sig")
to_tex(table_ablation, "table6_pipeline_ablation", "Neuro-symbolic pipeline ablations (perceptual questions).", "tab:ablation")

with pd.ExcelWriter(PAPER / "paper_tables.xlsx") as writer:
    for name, df in [("segmentation", table_seg), ("qa_main", table_main), ("qa_main_numeric", table_main_num),
                     ("presence_per_lesion", table_presence), ("grounding", table_grounding),
                     ("faithfulness", table_faith), ("significance", table_sig), ("pipeline_ablation", table_ablation)]:
        df.to_excel(writer, sheet_name=name[:31], index=False)

def best(df, col):
    r = df.loc[df[col].idxmax()]
    return f"{'Neuro-symbolic' if r.model == 'symbolic' else MODELS[r.model]['label'] + ' / ' + r.condition} ({r[col]:.3f})"

def to_md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        return "```\\n" + df.to_string(index=False) + "\\n```"

md_lines = [
    "# Results summary", "",
    f"Test images: {len(test_ids)}; perceptual questions: {len(items)}; VLMs: {', '.join(MODELS[k]['label'] for k in keys)}.", "",
    f"Segmentation macro Dice: {seg['macro_dice']:.3f} (MA {seg['dice_MA']:.3f}, HE {seg['dice_HE']:.3f}, EX {seg['dice_EX']:.3f}, SE {seg['dice_SE']:.3f}).",
    f"Best overall answer set F1: {best(table_main_num, 'overall_f1')}.",
    f"Best overall exact match: {best(table_main_num, 'overall_em')}.", "",
    "## Main QA table", to_md(table_main), "",
    "## Presence per lesion", to_md(table_presence.round(3)), "",
    "## Grounding", to_md(table_grounding.round(3)), "",
    "## Faithfulness", to_md(table_faith.round(3)), "",
    "## Significance", to_md(table_sig.round(4)) if not table_sig.empty else "(not available)", "",
    "## Pipeline ablations", to_md(table_ablation.round(3)),
]
(PAPER / "RESULTS.md").write_text("\\n".join(md_lines))
print("\\n".join(md_lines[:8]))
print("Paper outputs in", PAPER)""")

md("""## 14. Reporting notes

* Report the VLM model ids and revisions, greedy decoding, the 896-px input size and the exact prompts (Section 2).
* VLM answers are constrained to a closed vocabulary; state that free-text rationales were not scored.
* The oracle (`grounded_gold`) row is an upper bound, not a deployable system.
* The neuro-symbolic faithfulness test intervenes on image pixels; the VLM test intervenes on the evidence text. They answer related but different questions and should be described as such.
* Questions from one image are not independent: all CIs and paired tests resample images.""")

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "qwen3vl_env", "display_name": "qwen3vl_env", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("DDR_VLM_Evaluation.ipynb", "w"), indent=1)
print("wrote DDR_VLM_Evaluation.ipynb with", len(cells), "cells")
