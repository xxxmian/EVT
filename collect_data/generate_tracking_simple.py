"""
Generate 250 minimal object tracking questions (1 swap).
Saves to data/gradient_tasks/tracking_simple.jsonl
"""

import json
import os
import random
from collections import Counter

OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "gradient_tasks", "tracking_simple.jsonl")
SEED = 42
N_TRUE = 125
N_FALSE = 125

OBJECTS = ["ball", "cup"]
BOXES = ["box A", "box B"]


def make_example(rng):
    """Generate one tracking example. Returns (example_dict, answer_bool)."""
    # Random initial assignment
    if rng.random() < 0.5:
        pos = {"ball": "box A", "cup": "box B"}
    else:
        pos = {"ball": "box B", "cup": "box A"}

    # Describe initial state
    desc = f"The ball is in {pos['ball']}. The cup is in {pos['cup']}."

    # Swap
    swap_text = "The ball and the cup swap positions."
    pos["ball"], pos["cup"] = pos["cup"], pos["ball"]

    # Ask about a random object at a random position
    ask_obj = rng.choice(OBJECTS)
    ask_box = rng.choice(BOXES)
    question = f"Is the {ask_obj} now in {ask_box}?"

    answer = pos[ask_obj] == ask_box

    return {
        "input": f"{desc} {swap_text} {question}",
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
    for ex in all_examples[:6]:
        print(f"  input:  {ex['input']}")
        print(f"  target: {ex['target']}")
        print()


if __name__ == "__main__":
    main()
