"""Pilot, sample-size rule and the final run, stored in chunks of worlds."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .design import RUNS, contrast, registry
from .model import LEARNERS, generate_worlds, run_cohort

RECORD_KEYS = ("mastered", "truth_before", "truth_after", "entropy_before", "entropy_after")


def simulate(worlds):
    """Records of shape (worlds, runs, learners) for every cell and configuration."""
    n = len(worlds["initial"])
    out = {k: np.zeros((n, len(RUNS), LEARNERS), np.int8 if k == "mastered" else float) for k in RECORD_KEYS}
    for i, (cell, config) in enumerate(RUNS):
        records = run_cohort(worlds, cell, config)
        for k in RECORD_KEYS:
            out[k][:, i, :] = records[k]
    return out


def save_records(path, records, world_ids, seed_base):
    np.savez_compressed(
        path,
        world_ids=np.asarray(world_ids, dtype=np.int64),
        seed_base=np.int64(seed_base),
        runs=np.array([f"{cell.name}|{config.id}" for cell, config in RUNS]),
        **{k: records[k] for k in RECORD_KEYS},
    )


def load_records(paths, seed, worlds):
    parts = [np.load(p, allow_pickle=False) for p in sorted(paths)]
    expected = [f"{cell.name}|{config.id}" for cell, config in RUNS]
    for part in parts:
        if list(part["runs"]) != expected:
            raise ValueError("run layout differs from the design")
        if int(part["seed_base"]) != seed:
            raise ValueError("records were generated with a different seed")
    records = {k: np.concatenate([p[k] for p in parts]) for k in (*RECORD_KEYS, "world_ids")}
    if not np.array_equal(np.sort(records["world_ids"]), np.arange(worlds)):
        raise ValueError(f"world ids are not the complete set 0..{worlds - 1}")
    order = np.argsort(records["world_ids"])
    return {k: v[order] for k, v in records.items()}


def sizing_standard_deviations(mastered):
    return {c["id"]: float(np.std(contrast(mastered, c["terms"]), ddof=1)) for c in registry()["families"]["C"]}


def final_worlds(sd, config):
    """N = round_to * ceil(max(minimum, (z_C * multiplier * s / h)^2) / round_to) for the largest pilot SD."""
    spec = config["sample_size"]
    family_size = len(registry()["families"]["C"])
    z = NormalDist().inv_cdf(1 - spec["alpha"] / (2 * family_size))
    raw = (z * spec["sd_multiplier"] * sd / spec["half_width_pp"]) ** 2
    return spec["round_to"] * math.ceil(max(spec["minimum"], raw) / spec["round_to"])


def run_pilot(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n = config["pilot"]["worlds"]
    path = directory / "records.npz"
    if not path.exists():
        save_records(
            path, simulate(generate_worlds(config["seeds"]["pilot"], 0, n)), range(n), config["seeds"]["pilot"]
        )
    records = load_records([path], config["seeds"]["pilot"], n)
    sd = sizing_standard_deviations(records["mastered"])
    largest = max(sd, key=sd.get)
    return dict(pilot_worlds=n, sd_pp=sd, largest=largest, final_worlds=final_worlds(sd[largest], config))


def run_final(config, worlds, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    chunk = config["chunk"]
    base = config["seeds"]["final"]
    for start in range(0, worlds, chunk):
        stop = min(worlds, start + chunk)
        path = directory / f"chunk_{start:06d}_{stop:06d}.npz"
        if path.exists():
            continue
        save_records(path, simulate(generate_worlds(base, start, stop)), range(start, stop), base)
        print(f"final: {path.name}", flush=True)
