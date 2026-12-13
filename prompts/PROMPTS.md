# Exact VLM prompts

Generated with `build_prompt()` from `code/DDR_VLM_Evaluation.ipynb` (source: `code/build_vlm_notebook.py`, section 2). Greedy decoding, bfloat16, at most 192 new tokens, images resized to a maximum side of 896 px (LLaVA-Med: its processor's 336 px input). Malformed JSON is recovered by `parse_output()` where possible; outputs with no valid answer are scored as wrong.

## System prompt

```
You are assisting a research study on diabetic-retinopathy lesions in colour fundus photographs. Reply with a single JSON object and nothing else.
```

## Worked examples (test image 007-2403-100, predicted ROIs from the seed-42 baseline segmenter)

Conditions: `direct` = image only; `grounded_pred` = image + predicted ROIs; `evidence_only` = predicted ROIs only, no image; `grounded_gold` = image + ROIs from expert masks (same template as `grounded_pred`, with the gold ROI list). The image is passed as a separate image input, not as text.

### lesion_presence / direct
```
Question: Are microaneurysm lesions present?

The "answer" must be exactly "yes" or "no".

Return JSON: {"answer": "...", "cited_roi_ids": []}
```

### lesion_presence / grounded_pred
```
Lesion evidence produced by a lesion-segmentation model for this image is given below. Use it together with the image.

Detected lesion summary:
- microaneurysm: 1 ROI(s); sectors: middle-nasal/left
- haemorrhage: 1 ROI(s); sectors: inferior-central
- hard exudate: none detected
- soft exudate: none detected
Largest ROIs (up to 10 per lesion type):
- 007-2403-100:MA:1: depicts microaneurysm; located_in middle-nasal/left; area_pixels 11
- 007-2403-100:HE:1: depicts haemorrhage; located_in inferior-central; area_pixels 1010

Question: Are microaneurysm lesions present?

The "answer" must be exactly "yes" or "no".

Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. Cite only ROI ids listed above; never invent one.
```

### lesion_presence / evidence_only
```
No image is available. Answer only from the lesion evidence below, produced by a lesion-segmentation model.

Detected lesion summary:
- microaneurysm: 1 ROI(s); sectors: middle-nasal/left
- haemorrhage: 1 ROI(s); sectors: inferior-central
- hard exudate: none detected
- soft exudate: none detected
Largest ROIs (up to 10 per lesion type):
- 007-2403-100:MA:1: depicts microaneurysm; located_in middle-nasal/left; area_pixels 11
- 007-2403-100:HE:1: depicts haemorrhage; located_in inferior-central; area_pixels 1010

Question: Are microaneurysm lesions present?

The "answer" must be exactly "yes" or "no".

Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. Cite only ROI ids listed above; never invent one.
```

### lesion_location / direct
```
Question: Where are the microaneurysm lesions located?

Image sectors form a 3x3 grid over the image: rows superior (top), middle, inferior (bottom); columns nasal/left (left third), central, temporal/right (right third). The "answer" must be a comma-separated list of sectors chosen only from: superior-nasal/left, superior-central, superior-temporal/right, middle-nasal/left, middle-central, middle-temporal/right, inferior-nasal/left, inferior-central, inferior-temporal/right; or exactly "not present".

Return JSON: {"answer": "...", "cited_roi_ids": []}
```

### lesion_location / grounded_pred
```
Lesion evidence produced by a lesion-segmentation model for this image is given below. Use it together with the image.

Detected lesion summary:
- microaneurysm: 1 ROI(s); sectors: middle-nasal/left
- haemorrhage: 1 ROI(s); sectors: inferior-central
- hard exudate: none detected
- soft exudate: none detected
Largest ROIs (up to 10 per lesion type):
- 007-2403-100:MA:1: depicts microaneurysm; located_in middle-nasal/left; area_pixels 11
- 007-2403-100:HE:1: depicts haemorrhage; located_in inferior-central; area_pixels 1010

Question: Where are the microaneurysm lesions located?

Image sectors form a 3x3 grid over the image: rows superior (top), middle, inferior (bottom); columns nasal/left (left third), central, temporal/right (right third). The "answer" must be a comma-separated list of sectors chosen only from: superior-nasal/left, superior-central, superior-temporal/right, middle-nasal/left, middle-central, middle-temporal/right, inferior-nasal/left, inferior-central, inferior-temporal/right; or exactly "not present".

Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. Cite only ROI ids listed above; never invent one.
```

### lesion_location / evidence_only
```
No image is available. Answer only from the lesion evidence below, produced by a lesion-segmentation model.

Detected lesion summary:
- microaneurysm: 1 ROI(s); sectors: middle-nasal/left
- haemorrhage: 1 ROI(s); sectors: inferior-central
- hard exudate: none detected
- soft exudate: none detected
Largest ROIs (up to 10 per lesion type):
- 007-2403-100:MA:1: depicts microaneurysm; located_in middle-nasal/left; area_pixels 11
- 007-2403-100:HE:1: depicts haemorrhage; located_in inferior-central; area_pixels 1010

Question: Where are the microaneurysm lesions located?

Image sectors form a 3x3 grid over the image: rows superior (top), middle, inferior (bottom); columns nasal/left (left third), central, temporal/right (right third). The "answer" must be a comma-separated list of sectors chosen only from: superior-nasal/left, superior-central, superior-temporal/right, middle-nasal/left, middle-central, middle-temporal/right, inferior-nasal/left, inferior-central, inferior-temporal/right; or exactly "not present".

Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. Cite only ROI ids listed above; never invent one.
```

### supporting_evidence / direct
```
Question: Which observed lesions support the presence of diabetic retinopathy?

The "answer" must be a comma-separated list chosen only from: microaneurysm, haemorrhage, hard exudate, soft exudate; or exactly "no annotated lesion evidence".

Return JSON: {"answer": "...", "cited_roi_ids": []}
```

### supporting_evidence / grounded_pred
```
Lesion evidence produced by a lesion-segmentation model for this image is given below. Use it together with the image.

Detected lesion summary:
- microaneurysm: 1 ROI(s); sectors: middle-nasal/left
- haemorrhage: 1 ROI(s); sectors: inferior-central
- hard exudate: none detected
- soft exudate: none detected
Largest ROIs (up to 10 per lesion type):
- 007-2403-100:MA:1: depicts microaneurysm; located_in middle-nasal/left; area_pixels 11
- 007-2403-100:HE:1: depicts haemorrhage; located_in inferior-central; area_pixels 1010

Question: Which observed lesions support the presence of diabetic retinopathy?

The "answer" must be a comma-separated list chosen only from: microaneurysm, haemorrhage, hard exudate, soft exudate; or exactly "no annotated lesion evidence".

Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. Cite only ROI ids listed above; never invent one.
```

### supporting_evidence / evidence_only
```
No image is available. Answer only from the lesion evidence below, produced by a lesion-segmentation model.

Detected lesion summary:
- microaneurysm: 1 ROI(s); sectors: middle-nasal/left
- haemorrhage: 1 ROI(s); sectors: inferior-central
- hard exudate: none detected
- soft exudate: none detected
Largest ROIs (up to 10 per lesion type):
- 007-2403-100:MA:1: depicts microaneurysm; located_in middle-nasal/left; area_pixels 11
- 007-2403-100:HE:1: depicts haemorrhage; located_in inferior-central; area_pixels 1010

Question: Which observed lesions support the presence of diabetic retinopathy?

The "answer" must be a comma-separated list chosen only from: microaneurysm, haemorrhage, hard exudate, soft exudate; or exactly "no annotated lesion evidence".

Return JSON: {"answer": "...", "cited_roi_ids": ["<ROI ids from the evidence that support the answer>"]}. Cite only ROI ids listed above; never invent one.
```
