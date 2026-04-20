#!/usr/bin/env python3
"""
Generate 3 navigate variant datasets.

Shared path generator: 3-6 random steps, step size 1-5.
Each variant has 250 examples (125 Yes + 125 No).

variant_A: "Move N units up/down/left/right" + "Did you return to the starting point?"
variant_B: "Take N steps north/south/east/west" + "What direction is your final position?"
           (answers limited to 4 cardinal directions, net displacement on single axis)
variant_C: "You are at (0,0). Move to (x1,y1). Then move to (x2,y2)..." + "Did you return?"
"""

import json
import random
import os

OUTPUT_DIR = "./pilot/spatialtask/navigate_variants/data"

DIRECTIONS_A = {(0, 1): "up", (0, -1): "down", (1, 0): "right", (-1, 0): "left"}
DIRECTIONS_B = {(0, 1): "north", (0, -1): "south", (1, 0): "east", (-1, 0): "west"}
DIR_VECTORS = [(0, 1), (0, -1), (1, 0), (-1, 0)]

# For variant_B answers
ANSWER_DIR_B = {(1, 0): "east", (-1, 0): "west", (0, 1): "north", (0, -1): "south"}


def generate_path(n_steps, return_to_origin):
    """Generate a random path with n_steps moves.
    If return_to_origin=True, the last move cancels remaining displacement.
    Returns list of (dx, dy, magnitude) tuples."""
    steps = []
    x, y = 0, 0

    if return_to_origin:
        # Generate n_steps - 1 random steps, then add a correcting step
        for _ in range(n_steps - 1):
            d = random.choice(DIR_VECTORS)
            mag = random.randint(1, 5)
            steps.append((d[0], d[1], mag))
            x += d[0] * mag
            y += d[1] * mag

        # Correcting: need to go (-x, -y) but in at most one step
        # If both x and y are nonzero, add two correcting steps
        if x != 0 and y != 0:
            # Add x-correction
            dx_dir = (-1, 0) if x > 0 else (1, 0)
            steps.append((dx_dir[0], dx_dir[1], abs(x)))
            # Add y-correction
            dy_dir = (0, -1) if y > 0 else (0, 1)
            steps.append((dy_dir[0], dy_dir[1], abs(y)))
        elif x != 0:
            dx_dir = (-1, 0) if x > 0 else (1, 0)
            steps.append((dx_dir[0], dx_dir[1], abs(x)))
        elif y != 0:
            dy_dir = (0, -1) if y > 0 else (0, 1)
            steps.append((dy_dir[0], dy_dir[1], abs(y)))
        else:
            # Already at origin, add a dummy round trip
            d = random.choice(DIR_VECTORS)
            mag = random.randint(1, 3)
            steps.append((d[0], d[1], mag))
            steps.append((-d[0], -d[1], mag))
    else:
        # Generate steps that do NOT return to origin
        for attempt in range(100):
            steps = []
            x, y = 0, 0
            for _ in range(n_steps):
                d = random.choice(DIR_VECTORS)
                mag = random.randint(1, 5)
                steps.append((d[0], d[1], mag))
                x += d[0] * mag
                y += d[1] * mag
            if x != 0 or y != 0:
                break
        # If still at origin after 100 tries (extremely unlikely), perturb last step
        if x == 0 and y == 0:
            d = random.choice(DIR_VECTORS)
            steps.append((d[0], d[1], 1))

    return steps


def generate_path_for_B(n_steps):
    """Generate a path for variant B where final displacement is on a single axis.
    Returns (steps, final_direction)."""
    for _ in range(200):
        steps = []
        x, y = 0, 0
        for _ in range(n_steps):
            d = random.choice(DIR_VECTORS)
            mag = random.randint(1, 5)
            steps.append((d[0], d[1], mag))
            x += d[0] * mag
            y += d[1] * mag
        # Check single-axis displacement
        if (x != 0 and y == 0):
            direction = "east" if x > 0 else "west"
            return steps, direction
        elif (x == 0 and y != 0):
            direction = "north" if y > 0 else "south"
            return steps, direction
    # Fallback: force single-axis
    steps = []
    x = 0
    for _ in range(n_steps):
        d = random.choice([(1, 0), (-1, 0)])
        mag = random.randint(1, 5)
        steps.append((d[0], d[1], mag))
        x += d[0] * mag
    if x == 0:
        steps.append((1, 0, 1))
        x = 1
    direction = "east" if x > 0 else "west"
    return steps, direction


def steps_to_positions(steps):
    """Convert steps to cumulative positions."""
    positions = [(0, 0)]
    x, y = 0, 0
    for dx, dy, mag in steps:
        x += dx * mag
        y += dy * mag
        positions.append((x, y))
    return positions


def make_variant_A(steps, return_to_origin):
    """Variant A: 'Move N units up/down/left/right'"""
    parts = []
    for dx, dy, mag in steps:
        direction = DIRECTIONS_A[(dx, dy)]
        parts.append(f"Move {mag} units {direction}.")
    instruction = " ".join(parts)
    question = f"{instruction} Did you return to the starting point?"
    answer = "Yes" if return_to_origin else "No"
    return {"input": question, "target": answer}


def make_variant_B(steps, final_direction):
    """Variant B: 'Take N steps north/south/east/west'"""
    parts = []
    for dx, dy, mag in steps:
        direction = DIRECTIONS_B[(dx, dy)]
        parts.append(f"Take {mag} steps {direction}.")
    instruction = " ".join(parts)
    question = f"{instruction} What direction is your final position from the starting point?"
    return {"input": question, "target": final_direction}


def make_variant_C(steps, return_to_origin):
    """Variant C: coordinate-based instructions"""
    positions = steps_to_positions(steps)
    parts = [f"You are at (0, 0)."]
    for i, (x, y) in enumerate(positions[1:], 1):
        if i == 1:
            parts.append(f"Move to ({x}, {y}).")
        else:
            parts.append(f"Then move to ({x}, {y}).")
    instruction = " ".join(parts)
    question = f"{instruction} Did you return to the starting point?"
    answer = "Yes" if return_to_origin else "No"
    return {"input": question, "target": answer}


def generate_variant_A(seed=42):
    random.seed(seed)
    examples = []
    # 125 Yes (return to origin)
    for _ in range(125):
        n_steps = random.randint(3, 6)
        steps = generate_path(n_steps, return_to_origin=True)
        examples.append(make_variant_A(steps, True))
    # 125 No
    for _ in range(125):
        n_steps = random.randint(3, 6)
        steps = generate_path(n_steps, return_to_origin=False)
        examples.append(make_variant_A(steps, False))
    random.shuffle(examples)
    return examples


def generate_variant_B(seed=43):
    random.seed(seed)
    examples = []
    # Generate 250 examples with balanced directions
    directions_needed = ["north", "south", "east", "west"] * 63  # ~252
    random.shuffle(directions_needed)
    count = 0
    for target_dir in directions_needed:
        if count >= 250:
            break
        n_steps = random.randint(3, 6)
        steps, final_dir = generate_path_for_B(n_steps)
        examples.append(make_variant_B(steps, final_dir))
        count += 1
    random.shuffle(examples)
    return examples[:250]


def generate_variant_C(seed=44):
    random.seed(seed)
    examples = []
    # 125 Yes
    for _ in range(125):
        n_steps = random.randint(3, 6)
        steps = generate_path(n_steps, return_to_origin=True)
        examples.append(make_variant_C(steps, True))
    # 125 No
    for _ in range(125):
        n_steps = random.randint(3, 6)
        steps = generate_path(n_steps, return_to_origin=False)
        examples.append(make_variant_C(steps, False))
    random.shuffle(examples)
    return examples


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for name, gen_fn in [("variant_A", generate_variant_A),
                          ("variant_B", generate_variant_B),
                          ("variant_C", generate_variant_C)]:
        examples = gen_fn()
        out = {"task": name, "examples": examples}
        path = os.path.join(OUTPUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"{name}: {len(examples)} examples saved to {path}")

        # Show a few examples
        for i in range(3):
            print(f"  [{i}] Q: {examples[i]['input'][:120]}...")
            print(f"       A: {examples[i]['target']}")

    # Verify balance
    for name in ["variant_A", "variant_C"]:
        path = os.path.join(OUTPUT_DIR, f"{name}.json")
        with open(path) as f:
            data = json.load(f)
        yes_count = sum(1 for e in data["examples"] if e["target"] == "Yes")
        no_count = sum(1 for e in data["examples"] if e["target"] == "No")
        print(f"\n{name}: Yes={yes_count}, No={no_count}")

    path_b = os.path.join(OUTPUT_DIR, "variant_B.json")
    with open(path_b) as f:
        data = json.load(f)
    from collections import Counter
    dirs = Counter(e["target"] for e in data["examples"])
    print(f"\nvariant_B direction distribution: {dict(dirs)}")


if __name__ == "__main__":
    main()
