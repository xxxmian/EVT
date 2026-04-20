"""
Generate 250 minimal spatial relative position judgment questions.
Each question gives one true spatial fact and asks about a (possibly different) relation.
Saves to data/gradient_tasks/relative_position.jsonl
"""

import json
import os
import random
from collections import Counter

OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "gradient_tasks", "relative_position.jsonl")
SEED = 42
N_TRUE = 125
N_FALSE = 125

RELATIONS = {
    "left":  ("is to the left of",  "Is {a} to the left of {b}?",  lambda ax, ay, bx, by: ax < bx),
    "right": ("is to the right of", "Is {a} to the right of {b}?", lambda ax, ay, bx, by: ax > bx),
    "above": ("is above",           "Is {a} above {b}?",           lambda ax, ay, bx, by: ay > by),
    "below": ("is below",           "Is {a} below {b}?",           lambda ax, ay, bx, by: ay < by),
}

HORIZONTAL = ["left", "right"]
VERTICAL = ["above", "below"]


def get_true_relations(ax, ay, bx, by):
    """Return list of relation keys that are true for A relative to B."""
    true_rels = []
    for key, (_, _, check_fn) in RELATIONS.items():
        if check_fn(ax, ay, bx, by):
            true_rels.append(key)
    return true_rels


def make_example(rng):
    """Generate one (input_text, target_bool, description_rel, question_rel) tuple."""
    while True:
        ax, ay = rng.randint(0, 4), rng.randint(0, 4)
        bx, by = rng.randint(0, 4), rng.randint(0, 4)
        if ax == bx and ay == by:
            continue

        true_rels = get_true_relations(ax, ay, bx, by)
        if not true_rels:
            continue

        # Pick a true relation for the description
        desc_rel = rng.choice(true_rels)
        desc_phrase = RELATIONS[desc_rel][0]
        desc_text = f"A {desc_phrase} B."

        # Pick a random relation for the question
        # Only pick from axes that are decidable (not same coordinate)
        askable = []
        if ax != bx:
            askable.extend(HORIZONTAL)
        if ay != by:
            askable.extend(VERTICAL)
        if not askable:
            continue

        q_rel = rng.choice(askable)
        q_text = RELATIONS[q_rel][1].format(a="A", b="B")

        # Determine answer
        answer = RELATIONS[q_rel][2](ax, ay, bx, by)

        return {
            "input": f"{desc_text} {q_text}",
            "target": str(answer),
        }, answer


def main():
    rng = random.Random(SEED)

    true_examples = []
    false_examples = []

    # Generate until we have enough of each
    attempts = 0
    while len(true_examples) < N_TRUE or len(false_examples) < N_FALSE:
        ex, answer = make_example(rng)
        if answer and len(true_examples) < N_TRUE:
            true_examples.append(ex)
        elif not answer and len(false_examples) < N_FALSE:
            false_examples.append(ex)
        attempts += 1

    all_examples = true_examples + false_examples
    rng.shuffle(all_examples)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Stats
    targets = [ex["target"] for ex in all_examples]
    dist = Counter(targets)
    print(f"Generated {len(all_examples)} examples -> {OUT_PATH}")
    print(f"Target distribution: {dict(dist)}")
    print(f"Attempts needed: {attempts}")

    # Show samples
    print("\nSamples:")
    for ex in all_examples[:8]:
        print(f"  input:  {ex['input']}")
        print(f"  target: {ex['target']}")
        print()


if __name__ == "__main__":
    main()
