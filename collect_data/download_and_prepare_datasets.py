"""
Download datasets from HuggingFace and prepare as unified JSONL format.
Saves to data/gradient_tasks/
"""

import json
import os
import re
from collections import Counter
from datasets import load_dataset

OUT_DIR = os.path.join(os.path.dirname(__file__), "data", "gradient_tasks")
os.makedirs(OUT_DIR, exist_ok=True)

summary = []


def save_jsonl(records, filename, dataset_name):
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    targets = [r["target"] for r in records]
    dist = Counter(targets)
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Samples: {len(records)}")
    print(f"Saved to: {path}")
    print(f"Target distribution:")
    for k, v in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v} ({v/len(records)*100:.1f}%)")

    summary.append({"name": dataset_name, "file": filename, "n": len(records),
                     "n_classes": len(dist)})


def parse_choices_parenthesized(text):
    """Parse '(A) xxx (B) xxx (C) xxx' style choices."""
    pattern = r'\(([A-Z])\)\s*([^(]+?)(?=\s*\([A-Z]\)|$)'
    matches = re.findall(pattern, text)
    if matches:
        return {letter: val.strip() for letter, val in matches}
    return None


def parse_choices_dashed(text):
    """Parse '- valid\\n- invalid' style choices."""
    pattern = r'^-\s*(.+)$'
    matches = re.findall(pattern, text, re.MULTILINE)
    return [m.strip() for m in matches] if matches else None


# ── 1. StepGame ──────────────────────────────────────────────
def download_stepgame():
    print("Downloading StepGame...")
    ds = load_dataset("michaelszx/StepGame", split="test")

    choices = ["above", "below", "left", "right",
               "upper-left", "upper-right", "lower-left", "lower-right"]

    records = []
    for khop in [1, 2]:
        subset = [ex for ex in ds if ex.get("k_hop") == khop or ex.get("k") == khop]
        if not subset:
            for ex in ds:
                k_val = ex.get("k_hop") or ex.get("k") or ex.get("hop")
                if k_val == khop:
                    subset.append(ex)

        selected = subset[:125]
        print(f"  k_hop={khop}: found {len(subset)}, using {len(selected)}")

        for ex in selected:
            story = ex.get("story", "")
            if isinstance(story, list):
                story = " ".join(story)
            question = ex.get("question", "")
            label = ex.get("label", ex.get("answer", ""))

            records.append({
                "input": f"{story} {question}".strip(),
                "target": str(label),
                "choices": choices
            })

    save_jsonl(records, "stepgame.jsonl", "StepGame")


# ── 2-7. BBH datasets ───────────────────────────────────────
def download_bbh(subset_name, output_file, display_name,
                 fixed_choices=None, generative=False):
    print(f"Downloading BBH/{subset_name}...")
    ds = load_dataset("lukaemon/bbh", subset_name, split="test")

    records = []
    for ex in ds:
        inp = ex["input"]
        target = ex["target"]

        if generative:
            choices = None
        elif fixed_choices is not None:
            choices = fixed_choices
            # target is already text for dashed-choice tasks
        else:
            # Parse (A)/(B)/(C) style choices
            choice_map = parse_choices_parenthesized(inp)
            if choice_map:
                choices = list(choice_map.values())
                # Resolve target like "(A)" to actual text
                letter_match = re.match(r'\(([A-Z])\)', target)
                if letter_match:
                    letter = letter_match.group(1)
                    target = choice_map.get(letter, target)
            else:
                # Try dashed choices
                dashed = parse_choices_dashed(inp)
                choices = dashed

        records.append({
            "input": inp,
            "target": target,
            "choices": choices
        })

    records = records[:250]
    save_jsonl(records, output_file, display_name)


# ── Run all ──────────────────────────────────────────────────
if __name__ == "__main__":
    download_stepgame()

    download_bbh("tracking_shuffled_objects_three_objects",
                 "tracking_shuffled.jsonl",
                 "BBH - tracking_shuffled_objects")

    download_bbh("temporal_sequences",
                 "temporal_sequences.jsonl",
                 "BBH - temporal_sequences")

    download_bbh("logical_deduction_three_objects",
                 "logical_deduction.jsonl",
                 "BBH - logical_deduction")

    download_bbh("formal_fallacies",
                 "formal_fallacies.jsonl",
                 "BBH - formal_fallacies",
                 fixed_choices=["valid", "invalid"])

    download_bbh("dyck_languages",
                 "dyck_languages.jsonl",
                 "BBH - dyck_languages",
                 generative=True)

    download_bbh("word_sorting",
                 "word_sorting.jsonl",
                 "BBH - word_sorting",
                 generative=True)

    # Print summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Dataset':<40} {'Samples':>8} {'Classes':>8}")
    print(f"{'-'*40} {'-'*8} {'-'*8}")
    for s in summary:
        cls = str(s['n_classes']) if s['n_classes'] else "gen"
        print(f"{s['name']:<40} {s['n']:>8} {cls:>8}")
    print(f"\nTotal files: {len(summary)}")
    print(f"Output dir: {os.path.abspath(OUT_DIR)}")
