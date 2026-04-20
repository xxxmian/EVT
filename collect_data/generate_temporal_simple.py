"""
Generate 250 minimal temporal ordering judgment questions.
Saves to data/gradient_tasks/temporal_simple.jsonl
"""

import json
import os
import random
from collections import Counter

OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "gradient_tasks", "temporal_simple.jsonl")
SEED = 42
N_TRUE = 125
N_FALSE = 125

# (base form, past tense, base form for "Did Alice ___", gerund for "before/after ___")
EVENTS = [
    ("wake up",       "woke up",           "wake up",           "waking up"),
    ("eat breakfast", "ate breakfast",      "eat breakfast",     "eating breakfast"),
    ("brush teeth",   "brushed her teeth",  "brush her teeth",   "brushing her teeth"),
    ("go to school",  "went to school",     "go to school",      "going to school"),
    ("have lunch",    "had lunch",          "have lunch",        "having lunch"),
    ("go home",       "went home",          "go home",           "going home"),
    ("do homework",   "did her homework",   "do her homework",   "doing her homework"),
    ("eat dinner",    "ate dinner",         "eat dinner",        "eating dinner"),
    ("take a shower", "took a shower",      "take a shower",     "taking a shower"),
    ("go to sleep",   "went to sleep",      "go to sleep",       "going to sleep"),
]


def make_example(rng):
    """Generate one temporal ordering example."""
    e1, e2 = rng.sample(EVENTS, 2)

    # Decide true order: first_event happened before second_event
    if rng.random() < 0.5:
        first, second = e1, e2
    else:
        first, second = e2, e1

    # Statement: randomly use "before" or "after"
    if rng.random() < 0.5:
        statement = f"Alice {first[1]} before {second[3]}."
    else:
        statement = f"Alice {second[1]} after {first[3]}."

    # Question: randomly pick a framing (use base form after "Did Alice")
    q_type = rng.randint(0, 3)
    if q_type == 0:
        question = f"Did Alice {first[2]} before {second[3]}?"
        answer = True
    elif q_type == 1:
        question = f"Did Alice {second[2]} before {first[3]}?"
        answer = False
    elif q_type == 2:
        question = f"Did Alice {second[2]} after {first[3]}?"
        answer = True
    else:
        question = f"Did Alice {first[2]} after {second[3]}?"
        answer = False

    return {
        "input": f"{statement} {question}",
        "target": str(answer),
    }, answer


def main():
    rng = random.Random(SEED)

    true_examples = []
    false_examples = []

    while len(true_examples) < N_TRUE or len(false_examples) < N_FALSE:
        ex, answer = make_example(rng)
        if answer and len(true_examples) < N_TRUE:
            true_examples.append(ex)
        elif not answer and len(false_examples) < N_FALSE:
            false_examples.append(ex)

    all_examples = true_examples + false_examples
    rng.shuffle(all_examples)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    dist = Counter(ex["target"] for ex in all_examples)
    print(f"Generated {len(all_examples)} examples -> {OUT_PATH}")
    print(f"Target distribution: {dict(dist)}")

    print("\nSamples:")
    for ex in all_examples[:8]:
        print(f"  input:  {ex['input']}")
        print(f"  target: {ex['target']}")
        print()


if __name__ == "__main__":
    main()
