"""Post hoc summaries added in the IJC revision (lookahead levels and contrasts, cumulative cohort differences,
first-learner shares), computed from the saved final records data/final/chunk_*.npz of the replication package.
Usage (from the repository root): python scripts/post_hoc_ijc.py data/final"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

Z = 1.959963984540054
CELL = "H18_r0.05_omitted"


def interval(x):
    mean = x.mean()
    se = x.std(ddof=1) / math.sqrt(len(x))
    return f"{mean:+.3f} ({mean - Z * se:+.3f}; {mean + Z * se:+.3f})"


def main(directory):
    parts = [np.load(f) for f in sorted(glob.glob(f"{directory}/chunk_*.npz"))]
    if not parts:
        sys.exit(f"no chunk_*.npz in {directory}")
    runs = list(parts[0]["runs"])
    if any(list(p["runs"]) != runs for p in parts):
        sys.exit("chunks differ in their run labels")
    worlds = np.concatenate([p["world_ids"] for p in parts])
    if not np.array_equal(np.sort(worlds), np.arange(len(worlds))):
        sys.exit("world ids are not a complete set 0..n-1")
    root = Path(directory).resolve().parents[1]
    expected = json.loads((root / "results" / "sample_size.json").read_text())["final_worlds"]
    if len(worlds) != expected:
        sys.exit(f"{len(worlds)} worlds, expected {expected}")
    seed = json.loads((root / "config" / "study.json").read_text())["seeds"]["final"]
    if any(int(p["seed_base"]) != seed for p in parts):
        sys.exit("chunks were not generated with the final seed")
    mastered = np.concatenate([p["mastered"] for p in parts]).astype(float) * 100 / 6
    col = {name: runs.index(f"{CELL}|{name}") for name in
           ("gi_k2_dw0.25", "average_dw0.25", "lookahead2_dw0.25", "reset_lookahead2_dw0.25")}
    gi, av, la = (mastered[:, col[k], :] for k in ("gi_k2_dw0.25", "average_dw0.25", "lookahead2_dw0.25"))
    la_reset = mastered[:, col["reset_lookahead2_dw0.25"], :]
    print("worlds", len(mastered))
    print("lookahead levels, first/cohort: shared", round(la[:, 0].mean(), 3), round(la.mean(1).mean(), 3),
          "reset", round(la_reset[:, 0].mean(), 3), round(la_reset.mean(1).mean(), 3))
    for name, other in (("averaging", av), ("GI", gi)):
        print(f"lookahead minus {name}: first", interval(la[:, 0] - other[:, 0]),
              "cohort", interval(la.mean(1) - other.mean(1)))
    diff = gi - av
    for n in range(1, 11):
        print("cumulative L =", n, interval(diff[:, :n].mean(1)))
    first = diff[:, 0]
    print("first-learner shares, % fewer/equal/more:", *(round(100 * v, 2) for v in
          ((first < 0).mean(), (first == 0).mean(), (first > 0).mean())))


if __name__ == "__main__":
    main(sys.argv[1])
