#!/usr/bin/env python3
"""Screen all BBH tasks for a given Qwen3-VL dense model — baseline accuracy only.

We iterate every BBH task, use the first 3 examples as few-shot demos, eval the next
N_SAMPLES examples, and save a ranked table. Tasks with accuracy >= --threshold and
*including navigate + boolean_expressions* are the candidates for intervention.
"""
import argparse
import json
import os
import sys
import time

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, load_model_and_processor  # noqa: E402
from bbh_tasks import (BBH_DIR, REQUIRED_TASKS, build_prompt, extract_answer,  # noqa: E402
                       get_demos, is_correct)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def list_tasks():
    return sorted(f[:-5] for f in os.listdir(BBH_DIR) if f.endswith(".json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    hf_id = MODELS[args.model]["hf_id"]
    out_dir = os.path.join(BASE_DIR, "results", args.model)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {hf_id}…")
    model, processor = load_model_and_processor(args.model)
    tokenizer = processor.tokenizer
    device = next(model.parameters()).device

    tasks = list_tasks()
    print(f"Screening {len(tasks)} BBH tasks with n_samples={args.n_samples}…")

    rows = []
    t0 = time.time()
    for task_name in tasks:
        try:
            demos, exs = get_demos(task_name, n_samples=args.n_samples)
            exs = exs[:args.n_samples]
            if not exs:
                continue
            correct = 0
            for ex in tqdm(exs, desc=task_name[:28], leave=False):
                prompt = build_prompt(demos, ex["input"])
                ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
                with torch.no_grad():
                    out = model.generate(
                        ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                        pad_token_id=tokenizer.eos_token_id)
                gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
                pred = extract_answer(gen, task_name)
                if is_correct(pred, ex["target"], task_name):
                    correct += 1
            acc = correct / len(exs)
            rows.append({"task": task_name, "accuracy": acc, "n": len(exs)})
            print(f"  {task_name:<42} {acc:.1%}")
        except Exception as e:
            print(f"  {task_name:<42} ERROR: {e}")
            rows.append({"task": task_name, "accuracy": None, "error": str(e)})

    rows.sort(key=lambda r: (r["accuracy"] is None, -(r["accuracy"] or 0)))
    viable = [r["task"] for r in rows
              if r.get("accuracy") is not None and r["accuracy"] >= args.threshold]
    # Ensure required tasks are always in the selection
    selected = list(dict.fromkeys(REQUIRED_TASKS + viable))

    result = {
        "model": args.model, "hf_id": hf_id, "n_samples": args.n_samples,
        "threshold": args.threshold,
        "tasks": rows,
        "viable": viable,
        "selected_for_intervention": selected,
        "elapsed_s": time.time() - t0,
    }
    out_path = os.path.join(out_dir, "screening.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved → {out_path}")
    print(f"Viable (≥{args.threshold:.0%}): {viable}")
    print(f"Selected for intervention: {selected}")


if __name__ == "__main__":
    main()
