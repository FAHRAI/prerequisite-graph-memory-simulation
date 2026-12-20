"""Command-line entry point: ``python -m prerequisite_memory <command>``.

pilot        simulate the pilot worlds and derive the final number of worlds
final        simulate the final worlds in chunks
analyze      prespecified families, descriptive contrasts, diagnostic and trajectories
robustness   simulate and analyze the true-graph-outside-candidates variants
figures      Figures 1 and 2 from results/analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import analysis, experiment, robustness

ROOT = Path.cwd()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="prerequisite_memory")
    parser.add_argument("command", choices=["pilot", "final", "analyze", "robustness", "figures"])
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "study.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    data, results = args.data, args.results

    if args.command == "pilot":
        _write(results / "sample_size.json", experiment.run_pilot(config, data / "pilot"))
    elif args.command == "final":
        worlds = json.loads((results / "sample_size.json").read_text())["final_worlds"]
        experiment.run_final(config, worlds, data / "final")
    elif args.command == "analyze":
        worlds = json.loads((results / "sample_size.json").read_text())["final_worlds"]
        chunks = sorted((data / "final").glob("chunk_*.npz"))
        records = experiment.load_records(chunks, config["seeds"]["final"], worlds)
        _write(results / "analysis.json", analysis.analyze(records, config["diagnostic_reference_pp"]))
        analysis.write_world_endpoints(records, results / "world_endpoints.csv.gz")
    elif args.command == "robustness":
        path = data / "robustness" / "records.npz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            robustness.run(config, path)
        _write(results / "robustness.json", robustness.analyze(path, config))
    elif args.command == "figures":
        from . import figures

        figures.make_all(results, args.figures)


if __name__ == "__main__":
    main()
