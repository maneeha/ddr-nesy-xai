"""Creates DDR_run.ipynb from the main notebook: skips %pip, allows JSON config overrides via
NSXAI_OVERRIDES, and skips the download when the data is already present."""
import copy
import json

nb = json.load(open("DDR_ROI_Grounded_NeuroSymbolic_Explainability.ipynb"))
run = copy.deepcopy(nb)
run["cells"][2]["source"] = "# %pip install cell skipped: dependencies provided by ./.venv\n"
cfg = "".join(run["cells"][4]["source"])
run["cells"][4]["source"] = cfg.replace("CFG = Config()", 'import dataclasses\nCFG = Config()\nif os.environ.get("NSXAI_OVERRIDES"):\n    CFG = dataclasses.replace(CFG, **json.loads(os.environ["NSXAI_OVERRIDES"]))\nprint(CFG)')
dl = "".join(run["cells"][6]["source"])
run["cells"][6]["source"] = dl.replace("downloaded_path = snapshot_download(", 'if (DATA_ROOT / "lesion_segmentation" / "images" / "train").exists():\n    downloaded_path = str(DATA_ROOT)  # already downloaded on the login node\nelse:\n  downloaded_path = snapshot_download(')
for c in run["cells"]:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(run, open("DDR_run.ipynb", "w"), indent=1)
print("wrote DDR_run.ipynb")
