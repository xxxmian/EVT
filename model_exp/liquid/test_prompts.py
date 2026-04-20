#!/usr/bin/env python3
"""Test different prompt formats on a few examples to find what works."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"
DATA_DIR = "./BIG-Bench-Hard/bbh"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model.eval()

# Load a few examples from each task
with open(os.path.join(DATA_DIR, "navigate.json")) as f:
    nav_examples = json.load(f)["examples"][:5]
with open(os.path.join(DATA_DIR, "boolean_expressions.json")) as f:
    bool_examples = json.load(f)["examples"][:5]

# Prompt templates to test
TEMPLATES = {
    "cot_original": "Q: {question}\nLet's think step by step.\nA:",
    "direct": "Q: {question}\nA:",
    "fewshot_nav": (
        "If you follow these instructions, do you return to the starting point?\n\n"
        "Example 1:\nTake 1 step. Take 1 step. Turn around. Take 2 steps.\n"
        "Answer: Yes\n\n"
        "Example 2:\nTake 3 steps. Take 1 step. Turn around. Take 2 steps.\n"
        "Answer: No\n\n"
        "Question:\n{question}\n"
        "Answer:"
    ),
    "fewshot_bool": (
        "Evaluate the boolean expression and answer with True or False.\n\n"
        "not ( True ) and ( True ) = False\n"
        "True and not not ( not False ) = True\n"
        "not True and ( True ) = False\n\n"
        "{question} ="
    ),
}


def generate(prompt, max_tokens=64):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=max_tokens, do_sample=False)
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)


# Test navigate
print("\n" + "=" * 60)
print("NAVIGATE")
print("=" * 60)
for tmpl_name in ["cot_original", "direct", "fewshot_nav"]:
    print(f"\n--- Template: {tmpl_name} ---")
    for ex in nav_examples[:3]:
        prompt = TEMPLATES[tmpl_name].format(question=ex["input"])
        gen = generate(prompt)
        print(f"  target={ex['target']:3s} | gen: {gen[:100]}")

# Test boolean_expressions
print("\n" + "=" * 60)
print("BOOLEAN_EXPRESSIONS")
print("=" * 60)
for tmpl_name in ["cot_original", "direct", "fewshot_bool"]:
    print(f"\n--- Template: {tmpl_name} ---")
    for ex in bool_examples[:3]:
        prompt = TEMPLATES[tmpl_name].format(question=ex["input"])
        gen = generate(prompt)
        print(f"  target={ex['target']:5s} | gen: {gen[:100]}")
