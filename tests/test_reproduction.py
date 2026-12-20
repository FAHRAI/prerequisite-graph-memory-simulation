import json
from pathlib import Path

import numpy as np
import pytest

from prerequisite_memory import analysis, experiment, robustness
from prerequisite_memory.design import RUNS, registry
from prerequisite_memory.model import generate_worlds, run_cohort

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "study.json").read_text())
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def test_simulator_reproduces_recorded_final_worlds():
    recorded = np.load(Path(__file__).parent / "data" / "final_worlds_0000_0004.npz")
    worlds = generate_worlds(CONFIG["seeds"]["final"], 0, 4)
    for i, (cell, config) in enumerate(RUNS):
        records = run_cohort(worlds, cell, config)
        for key in experiment.RECORD_KEYS:
            np.testing.assert_array_equal(records[key], recorded[key][:, i], err_msg=f"{cell.name}|{config.id}|{key}")


def test_registry_sizes():
    families = registry()["families"]
    assert {k: len(v) for k, v in families.items()} == {"A": 1, "B": 3, "C": 20, "D": 8}


def test_reported_primary_result():
    primary = json.loads((RESULTS / "analysis.json").read_text())["families"]["A"]["D_H18_r0.05_k2_DW0.25"]
    assert primary["n"] == 14336
    assert (round(primary["mean"], 3), round(primary["lo"], 3), round(primary["hi"], 3)) == (2.595, 2.512, 2.677)
    assert primary["reject_H0"] is True


def test_final_size_follows_from_pilot():
    sizing = json.loads((RESULTS / "sample_size.json").read_text())
    assert experiment.final_worlds(sizing["sd_pp"][sizing["largest"]], CONFIG) == sizing["final_worlds"] == 14336


def test_reported_robustness_result():
    variants = json.loads((RESULTS / "robustness.json").read_text())["variants"]
    assert round(variants["M1"]["memory_difference"]["mean"], 3) == 2.551
    assert round(variants["M2"]["memory_difference"]["mean"], 3) == 2.589
    assert all(v["memory_difference"]["decision"] == "preserved" for v in variants.values())


@pytest.mark.skipif(not (DATA / "final").exists(), reason="final records not downloaded")
def test_analysis_reproduces_from_final_records():
    worlds = json.loads((RESULTS / "sample_size.json").read_text())["final_worlds"]
    records = experiment.load_records(sorted((DATA / "final").glob("chunk_*.npz")), CONFIG["seeds"]["final"], worlds)
    result = json.loads(json.dumps(analysis.analyze(records, CONFIG["diagnostic_reference_pp"])))
    assert result == json.loads((RESULTS / "analysis.json").read_text())


@pytest.mark.skipif(not (DATA / "robustness").exists(), reason="robustness records not downloaded")
def test_robustness_reproduces_from_records():
    result = json.loads(json.dumps(robustness.analyze(DATA / "robustness" / "records.npz", CONFIG)))
    assert result == json.loads((RESULTS / "robustness.json").read_text())
