"""Compares loss variants of the reasoner-aligned training objective.

Baseline (all lambdas 0) = ddr_nsxai/results (seed 42) plus runs/base_s*/ if present.
Variants = runs/<name>_s<seed>/results. Writes ddr_nsxai/results/loss_ablation/.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "ddr_nsxai" / "results" / "loss_ablation"
OUT.mkdir(parents=True, exist_ok=True)
LESIONS = ("MA", "HE", "EX", "SE")
PERCEPTUAL = {"lesion_presence", "lesion_location", "supporting_evidence"}
LABELS = {"base": "Baseline (BCE + Dice)", "exist": "+ L_∃", "exist_loc": "+ L_∃ + L_loc", "cf": "+ L_cf", "full": "+ L_∃ + L_loc + L_cf (full)", "lam_e025_l050_k16": "Full, λ_∃=0.25, k=16"}
ORDER = list(LABELS)
N_BOOT, SEED = 2000, 42

runs = {("base", 42): HERE / "ddr_nsxai" / "results"}
for d in sorted((HERE / "runs").glob("*_s*")):
    m = re.fullmatch(r"(.+)_s(\d+)", d.name)
    if m and (d / "results" / "summary.json").exists():
        runs[(m.group(1), int(m.group(2)))] = d / "results"

def load(res: Path):
    summary = json.loads((res / "summary.json").read_text())
    preds = pd.read_json(res / "qa_predictions_with_proof_scores.jsonl", lines=True)
    preds = preds[preds.question_type.isin(PERCEPTUAL)].copy()
    preds["lesion_code"] = preds.qa_id.str.split(":").str[2]
    return summary, preds

def presence_metrics(preds: pd.DataFrame) -> dict:
    out = {}
    pres = preds[preds.question_type == "lesion_presence"]
    bas = []
    for c in LESIONS:
        p = pres[pres.lesion_code == c]
        g, y = p.gold_answer.eq("yes"), p.predicted_answer.eq("yes")
        sens = (g & y).sum() / max(g.sum(), 1)
        spec = (~g & ~y).sum() / max((~g).sum(), 1)
        out[f"{c}_sens"], out[f"{c}_spec"] = sens, spec
        bas.append((sens + spec) / 2)
    out["presence_macro_BA"] = float(np.mean(bas))
    return out

rows, preds_by_run = [], {}
for (variant, seed), res in sorted(runs.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][1])):
    summary, preds = load(res)
    preds_by_run[(variant, seed)] = preds
    seg, cf = summary["segmentation"], summary["counterfactual"]
    rows.append({
        "variant": variant, "seed": seed, "label": LABELS.get(variant, variant),
        "best_epoch": summary.get("best_epoch"),
        "macro_dice": seg["macro_dice"], **{f"dice_{c}": seg[f"dice_{c}"] for c in LESIONS},
        **presence_metrics(preds),
        "presence_f1": preds[preds.question_type == "lesion_presence"].answer_set_f1.mean(),
        "location_f1": preds[preds.question_type == "lesion_location"].answer_set_f1.mean(),
        "evidence_f1": preds[preds.question_type == "supporting_evidence"].answer_set_f1.mean(),
        "qa_set_f1": preds.answer_set_f1.mean(), "qa_em": preds.exact_match.mean(),
        "proof_f1": preds.proof_f1.mean(),
        "cf_cited_flip": cf["cited_evidence_flip_rate"], "cf_control_flip": cf["irrelevant_evidence_flip_rate"],
        "cf_gap": cf["faithfulness_gap"],
    })
per_run = pd.DataFrame(rows)
per_run.to_csv(OUT / "per_run.csv", index=False)

metric_cols = [c for c in per_run.columns if c not in ("variant", "seed", "label", "best_epoch")]
agg = per_run.groupby("variant", sort=False)[metric_cols].agg(["mean", "std", "count"])
summary_rows = []
for variant in per_run.variant.unique():
    r = {"Objective": LABELS.get(variant, variant), "seeds": int(agg.loc[variant, ("macro_dice", "count")])}
    for col in metric_cols:
        mean, std = agg.loc[variant, (col, "mean")], agg.loc[variant, (col, "std")]
        r[col] = f"{mean:.3f}" + (f" ± {std:.3f}" if r["seeds"] > 1 else "")
    summary_rows.append(r)
table = pd.DataFrame(summary_rows)
table.to_csv(OUT / "loss_ablation_table.csv", index=False)

# Paired image-level bootstrap vs. the seed-matched baseline on identical questions
def paired(a: pd.DataFrame, b: pd.DataFrame, col: str):
    m = a[["qa_id", "image_id", col]].merge(b[["qa_id", col]], on="qa_id", suffixes=("_a", "_b"))
    m["d"] = m[f"{col}_a"] - m[f"{col}_b"]
    per = m.groupby("image_id").d.agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(per), (N_BOOT, len(per)))
    boots = per["sum"].to_numpy()[idx].sum(1) / per["count"].to_numpy()[idx].sum(1)
    return float(m.d.mean()), float(np.quantile(boots, .025)), float(np.quantile(boots, .975))

tests = []
for (variant, seed), preds in preds_by_run.items():
    if variant == "base" or ("base", seed) not in preds_by_run:
        continue
    base = preds_by_run[("base", seed)]
    for col, name in (("answer_set_f1", "QA set-F1"), ("exact_match", "QA EM"), ("proof_f1", "Proof F1")):
        d, lo, hi = paired(preds.astype({col: float}), base.astype({col: float}), col)
        tests.append({"comparison": f"{LABELS.get(variant, variant)} − baseline", "seed": seed, "metric": name,
                      "delta": d, "ci_low": lo, "ci_high": hi, "significant": not (lo <= 0 <= hi)})
    pa, pb = preds[preds.question_type == "lesion_presence"], base[base.question_type == "lesion_presence"]
    for c in LESIONS:
        d, lo, hi = paired(pa[pa.lesion_code == c].astype({"exact_match": float}), pb[pb.lesion_code == c].astype({"exact_match": float}), "exact_match")
        tests.append({"comparison": f"{LABELS.get(variant, variant)} − baseline", "seed": seed, "metric": f"{c} presence accuracy",
                      "delta": d, "ci_low": lo, "ci_high": hi, "significant": not (lo <= 0 <= hi)})
tests = pd.DataFrame(tests)
tests.to_csv(OUT / "paired_tests.csv", index=False)

# Pooled over seeds: per-question difference averaged across all seeds that have a matched baseline,
# then a paired image-level bootstrap (questions and images are identical across seeds).
def pooled(variant, col, mask=None):
    diffs = []
    for (v, seed), preds in preds_by_run.items():
        if v != variant or ("base", seed) not in preds_by_run:
            continue
        a, b = preds, preds_by_run[("base", seed)]
        if mask is not None:
            a, b = a[mask(a)], b[mask(b)]
        m = a[["qa_id", "image_id", col]].merge(b[["qa_id", col]], on="qa_id", suffixes=("_a", "_b"))
        diffs.append(m.assign(d=m[f"{col}_a"].astype(float) - m[f"{col}_b"].astype(float))[["qa_id", "image_id", "d"]])
    if not diffs:
        return None
    m = pd.concat(diffs).groupby(["qa_id", "image_id"], as_index=False).d.mean()
    per = m.groupby("image_id").d.agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(per), (N_BOOT, len(per)))
    boots = per["sum"].to_numpy()[idx].sum(1) / per["count"].to_numpy()[idx].sum(1)
    return len(diffs), float(m.d.mean()), float(np.quantile(boots, .025)), float(np.quantile(boots, .975))

pooled_rows = []
for variant in [v for v in ORDER if v != "base"]:
    specs = [("answer_set_f1", "QA set-F1", None), ("exact_match", "QA EM", None), ("proof_f1", "Proof F1", None)]
    specs += [("exact_match", f"{c} presence accuracy", (lambda c: lambda d: (d.question_type == "lesion_presence") & (d.lesion_code == c))(c)) for c in LESIONS]
    specs += [("answer_set_f1", "Location set-F1", lambda d: d.question_type == "lesion_location")]
    for col, name, mask in specs:
        r = pooled(variant, col, mask)
        if r:
            pooled_rows.append({"comparison": f"{LABELS[variant]} − baseline", "n_seeds": r[0], "metric": name, "delta": r[1],
                                "ci_low": r[2], "ci_high": r[3], "significant": not (r[2] <= 0 <= r[3])})
pooled_df = pd.DataFrame(pooled_rows)
pooled_df.to_csv(OUT / "pooled_tests.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(per_run.drop(columns=["label"]).round(3).to_string(index=False))
print()
if not tests.empty:
    print(tests.round(4).to_string(index=False))
print(); print(pooled_df.round(4).to_string(index=False))
print("\nwrote", OUT)
