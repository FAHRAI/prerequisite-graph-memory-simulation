"""Robustness experiment: the true prerequisite graph is not among the four candidates.

In the primary setting (omitted prerequisite, H = 18, prerequisite rate 0.05, k = 2, DW = 0.25)
the generator's true graph is replaced by
    M1: candidate graph 1 plus an unmodelled prerequisite A -> F;
    M2: candidate graph 1 without the modelled prerequisite C -> E.
The tutor's candidates and prior are unchanged.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .model import GRAPHS, LEARNERS, SKILLS, Cell, Policy, generate_worlds, run_cohort

Z = NormalDist().inv_cdf
CELL = Cell(18, 0.05, "omitted")
TRUTHS = {
    "M1": GRAPHS[1] + [(0, 5)],
    "M2": [e for e in GRAPHS[1] if e != (2, 4)],
}
CONFIGS = {
    "avg_shared": Policy("average", 0.0, 0.25, False),
    "avg_reset": Policy("average", 0.0, 0.25, True),
    "gi_shared": Policy("gi", 2.0, 0.25, False),
    "gi_reset": Policy("gi", 2.0, 0.25, True),
}
BELIEF_CONFIGS = ("gi_shared", "avg_shared")


def run(config, path, chunk=512):
    """Simulate all variants and configurations and save the records."""
    base = config["seeds"]["robustness"]
    n = config["robustness"]["worlds"]
    mastered = {f"{v}_{c}": np.zeros((n, LEARNERS), np.int8) for v in TRUTHS for c in CONFIGS}
    beliefs = {f"{v}_{c}": np.zeros((n, LEARNERS, len(GRAPHS))) for v in TRUTHS for c in BELIEF_CONFIGS}
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        worlds = generate_worlds(base, start, stop)
        for variant, edges in TRUTHS.items():
            for name, policy in CONFIGS.items():
                records = run_cohort(worlds, CELL, policy, truth_edges=edges)
                mastered[f"{variant}_{name}"][start:stop] = records["mastered"]
                if name in BELIEF_CONFIGS:
                    beliefs[f"{variant}_{name}"][start:stop] = records["belief_before"]
        print(f"robustness: {stop} worlds", flush=True)
    np.savez_compressed(path, seed_base=np.int64(base), **mastered, **{"belief_" + k: v for k, v in beliefs.items()})


def _summary(values, z):
    values = np.asarray(values, float)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    return dict(mean=mean, se=se, lo=mean - z * se, hi=mean + z * se, n=len(values))


def _mastery_pp(mastered, first=False):
    return 100 * (mastered[:, 0].astype(float) if first else mastered.mean(1)) / SKILLS


def analyze(path, config):
    """Memory-effect difference and direct GI-minus-averaging contrasts for each variant."""
    data = np.load(Path(path), allow_pickle=False)
    if int(data["seed_base"]) != config["seeds"]["robustness"]:
        raise ValueError("records were generated with a different seed")
    if any(data[k].shape[0] != config["robustness"]["worlds"] for k in data.files if k != "seed_base"):
        raise ValueError("records do not cover the configured number of worlds")
    result = dict(worlds=int(data["M1_gi_shared"].shape[0]), variants={})
    for variant in TRUTHS:

        def level(name, first=False, variant=variant):
            return _mastery_pp(data[f"{variant}_{name}"], first)

        delta = (level("gi_shared") - level("gi_reset")) - (level("avg_shared") - level("avg_reset"))
        memory = _summary(delta, Z(1 - 0.05 / 4))
        memory["decision"] = "preserved" if memory["lo"] > 0 else ("reversed" if memory["hi"] < 0 else "not_resolved")
        result["variants"][variant] = dict(
            truth_edges=TRUTHS[variant],
            memory_difference=memory,
            gi_minus_avg_shared_first=_summary(level("gi_shared", True) - level("avg_shared", True), Z(0.975)),
            gi_minus_avg_shared_cohort=_summary(level("gi_shared") - level("avg_shared"), Z(0.975)),
            gi_minus_avg_reset_cohort=_summary(level("gi_reset") - level("avg_reset"), Z(0.975)),
            levels={c: dict(first=float(level(c, True).mean()), cohort=float(level(c).mean())) for c in CONFIGS},
            per_learner_mastery={
                c: [float(100 * data[f"{variant}_{c}"][:, j].mean() / SKILLS) for j in range(LEARNERS)] for c in CONFIGS
            },
            graph1_mass_at_entry={
                c: [float(data[f"belief_{variant}_{c}"][:, j, 1].mean()) for j in range(LEARNERS)]
                for c in BELIEF_CONFIGS
            },
        )
    return result
