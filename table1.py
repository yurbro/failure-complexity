"""Prints Table 1 of the paper from example.json. Run: python table1.py"""

import json

ROWS = [
    ("Failures, worst-case bounds", None, None),
    ("Lower bound", "lower", None),
    ("Upper bound K_2", "planar_plant", "K"),
    ("Upper bound K", "upper", None),
    ("Failures, adversary", None, None),
    ("Algorithm 1", "adversary", "fails"),
    ("Algorithm 2", "planar_adversary", "fails"),
    ("Failures, PID loop", None, None),
    ("Algorithm 1", "plant", "fails"),
    ("Algorithm 2", "planar_plant", "fails"),
    ("Algorithm 2, two per ray", "two_plant", "fails"),
    ("Trials, PID loop", None, None),
    ("Algorithm 1", "plant", "trials"),
    ("Algorithm 2", "planar_plant", "trials"),
    ("Algorithm 2, two per ray", "two_plant", "trials"),
]
ACCURACIES = [0.2, 0.05, 0.01, 0.001]

with open("example.json") as f:
    results = {row["eps"]: row for row in json.load(f)}

print(f"{'Accuracy':<26}" + "".join(f"{eps:>9}" for eps in ACCURACIES))
for label, key, field in ROWS:
    if key is None:
        print(label)
        continue
    values = [results[eps][key] if field is None else results[eps][key][field] for eps in ACCURACIES]
    cells = [f"{v:.0e}" if field == "trials" else str(v) for v in values]
    print(f"  {label:<24}" + "".join(f"{c:>9}" for c in cells))
