#!/usr/bin/env python3
"""Merge 5 separate 32B block sweep JSONs into one combined file."""
import json, os, glob

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "results", "32B", "diffmean")

blocks = ["early", "mid", "late", "final", "all"]
merged = None

for block in blocks:
    pattern = os.path.join(OUT_DIR, f"sweep_{block}_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"WARNING: no file for block {block}")
        continue
    with open(files[-1]) as f:
        data = json.load(f)
    if merged is None:
        merged = {
            "model": data["model"], "hf_id": data["hf_id"],
            "n_samples": data["n_samples"], "num_layers": data["num_layers"],
            "baseline": data["baseline"], "interventions": []
        }
    merged["interventions"].extend(data["interventions"])

out_path = os.path.join(OUT_DIR, f"sweep_early-mid-late-final-all_a1.0_n{merged['n_samples']}.json")
with open(out_path, "w") as f:
    json.dump(merged, f, indent=2)
print(f"Merged {len(merged['interventions'])} entries → {out_path}")
