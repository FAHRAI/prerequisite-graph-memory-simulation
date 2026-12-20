"""Prespecified families, descriptive contrasts, the structural diagnostic and learner trajectories."""

from __future__ import annotations

import csv
import gzip
import io
import itertools
import math
from statistics import NormalDist

import numpy as np

from .design import CELLS, RUN_INDEX, RUNS, config_id, contrast, registry, terminal_mastery
from .model import LEARNERS, SKILLS

Z = NormalDist().inv_cdf
TRAJECTORY_CONFIGS = [
    config_id("gi", 2.0, 0.25, False),
    config_id("gi", 2.0, 0.25, True),
    config_id("average", 0.0, 0.25, False),
    config_id("average", 0.0, 0.25, True),
]
TRAJECTORY_UNITS = {
    "mastered": "percentage points",
    "truth_before": "percent probability",
    "truth_after": "percent probability",
    "entropy_before": "nats",
    "entropy_after": "nats",
}


def summarize(values, z):
    values = np.asarray(values, float)
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(len(values))
    mean = float(values.mean())
    return dict(mean=mean, sd=sd, se=se, lo=mean - z * se, hi=mean + z * se, n=len(values))


def analyze(records, diagnostic_reference_pp):
    mastered = records["mastered"]
    reg = registry()
    result = dict(families={}, descriptive={}, diagnostic={})

    for family, entries in reg["families"].items():
        result["families"][family] = {}
        for entry in entries:
            values = contrast(mastered, entry["terms"])
            if entry["test"] == "greater":
                row = summarize(values, Z(0.975))
                row["one_sided_lower"] = row["mean"] - Z(0.95) * row["se"]
                row["reject_H0"] = row["one_sided_lower"] > 0
            else:
                z = Z(1 - 0.05 / (2 * len(entries)))
                row = summarize(values, z)
                row["z"] = z
                row["excludes_zero"] = row["lo"] > 0 or row["hi"] < 0
            result["families"][family][entry["id"]] = row

    for entry in reg["descriptive"]:
        result["descriptive"][entry["id"]] = summarize(contrast(mastered, entry["terms"]), Z(0.975))
    transfer = contrast(mastered, reg["descriptive"][0]["terms"])
    direct = contrast(mastered, reg["descriptive"][1]["terms"])
    result["descriptive"]["T_vs_direct"] = dict(
        covariance=float(np.cov(transfer, direct)[0, 1]),
        variance_ratio_direct_over_T=float(direct.var(ddof=1) / transfer.var(ddof=1)),
    )

    values = contrast(mastered, reg["diagnostic"]["terms"])
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    if se == 0:
        diagnostic = dict(mean=mean, se=0.0, degenerate=True, flag=mean != 0)
    else:
        z = mean / se
        diagnostic = dict(
            mean=mean,
            se=se,
            z=z,
            p_two_sided=2 * NormalDist().cdf(-abs(z)),
            lo=mean - Z(0.975) * se,
            hi=mean + Z(0.975) * se,
            flag=abs(z) > Z(0.975),
            degenerate=False,
        )
    diagnostic["descriptive_reference_pp"] = diagnostic_reference_pp
    result["diagnostic"] = diagnostic

    scale = {"mastered": 100 / SKILLS, "entropy_before": 1, "entropy_after": 1}
    trajectories = {}
    for cell in CELLS:
        for config in TRAJECTORY_CONFIGS:
            i = RUN_INDEX[(cell.name, config)]
            trajectories[f"{cell.name}|{config}"] = {
                k: [summarize(scale.get(k, 100) * records[k][:, i, j], Z(0.975)) for j in range(LEARNERS)]
                for k in TRAJECTORY_UNITS
            }
    result["learner_trajectories"] = trajectories
    result["trajectory_units"] = TRAJECTORY_UNITS
    result["worlds"] = len(mastered)
    return result


def write_world_endpoints(records, path):
    with gzip.GzipFile(path, "wb", mtime=0) as gz, io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["world", "cell", "config", "C1_pp", "C10_pp"])
        for i, (cell, config) in enumerate(RUNS):
            first = 100 * terminal_mastery(records["mastered"][:, i, :], 1)
            cohort = 100 * terminal_mastery(records["mastered"][:, i, :], 10)
            writer.writerows(
                zip(
                    records["world_ids"].tolist(),
                    itertools.repeat(cell.name),
                    itertools.repeat(config.id),
                    first.tolist(),
                    cohort.tolist(),
                )
            )
