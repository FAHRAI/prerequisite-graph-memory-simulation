# Retaining prerequisite-graph beliefs across learners

Code, configuration and results for the paper

> O. Kholodniak, O. Prokhorov. *Retaining prerequisite-graph beliefs across learners in adaptive learning
> systems.* Manuscript, 2026.

## The study in brief

An adaptive tutor teaches six binary skills whose prerequisite structure is uncertain. It keeps a joint belief over
four candidate prerequisite graphs and the learner's mastery state, and teaches ten learners in sequence.

- **Policies.** Posterior averaging chooses the skill with the highest expected reward; the graph-information-bonus
  policy (GI) adds `k` times the expected information about the graph. Graph beliefs are either retained for the next
  learner (shared) or reset to the prior. Further configurations use a two-step lookahead or drop the reward for
  descendants.
- **Design.** Every simulated world is run in 8 cells (horizon 18 or 36, prerequisite acquisition rate 0.05 or 0.35,
  an expert graph that adds or omits a prerequisite) under 16 configurations, so all contrasts are paired. A pilot of
  512 worlds fixed the final sample of 14,336 worlds.
- **Primary result.** In the omitted-prerequisite setting with a short horizon and slow acquisition, the difference
  between GI and averaging in the effect of retained graph beliefs on cohort mastery is 2.595 percentage points
  (95% Monte Carlo interval [2.512, 2.677]). With retained beliefs GI exceeds averaging over the cohort but trails it
  for the first learner.
- **Robustness.** In two variants specified after the main analysis, with the true graph outside the candidate set (an unmodelled extra prerequisite, M1, or a missing
  modelled one, M2), the difference stays positive: 2.551 and 2.589 pp.

Before the pilot and the final data were generated, the original research implementation of the simulator, the
comparison specification and the seed allocation were fingerprinted with SHA-256 in a dated design record. This
repository is the replication package of that implementation. The dated records are available from the authors on
request.

## Repository layout

| Path | Contents |
|---|---|
| `src/prerequisite_memory/model.py` | Learners, candidate graphs, belief updates, policies and one cohort of ten learners |
| `src/prerequisite_memory/design.py` | Cells, configurations and the registry of contrasts (families A–D, descriptive, diagnostic) |
| `src/prerequisite_memory/experiment.py` | Pilot, sample-size rule and the final run in chunks of 512 worlds |
| `src/prerequisite_memory/analysis.py` | Prespecified families, descriptive contrasts, the structural diagnostic and learner trajectories |
| `src/prerequisite_memory/robustness.py` | The true-graph-outside-candidates experiment |
| `src/prerequisite_memory/figures.py` | Figures 1 and 2 of the first manuscript version (colour) |
| `scripts/make_figs_journal.py` | Figures 1 and 2 of the journal version (grayscale), from `results/analysis.json` |
| `scripts/post_hoc_ijc.py` | Post hoc summaries of the journal version: lookahead contrasts, cumulative cohort differences (Table S2), first-learner shares |
| `config/study.json` | Seeds, pilot size and sample-size parameters |
| `results/` | Outputs reported in the paper |
| `tests/` | Reproduction checks against recorded worlds and released results |

## Reproducing the results

The recorded run used Python 3.12 and NumPy 2.3.5 on macOS (arm64) with single-threaded BLAS.
The package defaults VECLIB_MAXIMUM_THREADS and OPENBLAS_NUM_THREADS to 1 when unset.
Other platforms or thread settings may differ in the last digits.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest
python -m prerequisite_memory figures   # figures of the first (colour) version
```

`pytest` re-simulates four recorded final worlds under all 128 cell–configuration runs and checks the reported
values. With the raw records (see [Data](#data)) extracted into the repository root (the archive contains `data/`), it also recomputes the full analysis and the
robustness experiment. The commands

```bash
python -m prerequisite_memory pilot        # pilot standard deviations and the final number of worlds
python -m prerequisite_memory final        # final worlds; existing chunks are kept
python -m prerequisite_memory analyze      # results/analysis.json and results/world_endpoints.csv.gz
python -m prerequisite_memory robustness   # results/robustness.json
```

reuse existing records and simulate only what is missing; on an empty `data/` directory they rerun the study.
The post hoc summaries need the final records in `data/final`; the journal figures need only
`results/analysis.json` (they use Arial; another font changes the rendering slightly):

```bash
python scripts/post_hoc_ijc.py data/final
python scripts/make_figs_journal.py         # writes figures/journal/
```

## Results

| File | Contents |
|---|---|
| `sample_size.json` | Pilot standard deviations of the family C contrasts and the final number of worlds |
| `analysis.json` | Families A–D, 310 descriptive contrasts, the diagnostic and per-learner trajectories |
| `world_endpoints.csv.gz` | First-learner and cohort terminal mastery for every world, cell and configuration |
| `robustness.json` | Memory-effect difference, direct contrasts and per-learner levels for variants M1 and M2 |

## Data

The raw pilot, final and robustness records (`data/`, 335 MB) are archived on Zenodo:
https://doi.org/10.5281/zenodo.25459323

## Citation and license

See `CITATION.cff`. Code: MIT. Results, data and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
