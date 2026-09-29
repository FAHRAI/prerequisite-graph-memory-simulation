"""Factorial design and the registry of contrasts.

Every world is simulated in all 8 cells (horizon x prerequisite rate x omitted/added prerequisite)
under all 16 policy configurations, so contrasts are paired within worlds. A contrast is a list of
terms ``(cell, configuration, learners, weight)``; ``learners`` is 1 for the first learner and 10
for the cohort mean of terminal mastery. Values are in percentage points.
"""

from __future__ import annotations

import numpy as np

from .model import SKILLS, Cell, Policy

SETTINGS = [(18, 0.05), (18, 0.35), (36, 0.05), (36, 0.35)]
CELLS = [Cell(h, r, case) for h in (18, 36) for r in (0.05, 0.35) for case in ("added", "omitted")]

CONFIGS = []
for _reset in (False, True):
    CONFIGS.append(Policy("average", 0.0, 0.25, _reset))
    CONFIGS += [Policy("gi", k, 0.25, _reset) for k in (0.5, 1.0, 2.0, 4.0)]
    CONFIGS.append(Policy("lookahead2", 0.0, 0.25, _reset))
    CONFIGS += [Policy("average", 0.0, 0.0, _reset), Policy("gi", 2.0, 0.0, _reset)]

RUNS = [(cell, config) for cell in CELLS for config in CONFIGS]
RUN_INDEX = {(cell.name, config.id): i for i, (cell, config) in enumerate(RUNS)}


def cell_name(horizon, rate, case):
    return f"H{horizon}_r{rate:g}_{case}"


def config_id(kind, k, weight, reset):
    return Policy(kind, k, weight, reset).id


def outcome(horizon, rate, case, kind, k, weight, reset, learners):
    return [(cell_name(horizon, rate, case), config_id(kind, k, weight, reset), learners, 1.0)]


def combine(*parts):
    return [(c, g, n, sign * w) for sign, terms in parts for c, g, n, w in terms]


def memory_effect(horizon, rate, case, kind, k, weight, learners=10):
    """Shared minus reset beliefs: the effect of retaining graph information across learners."""
    return combine(
        (1, outcome(horizon, rate, case, kind, k, weight, False, learners)),
        (-1, outcome(horizon, rate, case, kind, k, weight, True, learners)),
    )


def gi_minus_average_memory(horizon, rate, k, weight):
    return combine(
        (1, memory_effect(horizon, rate, "omitted", "gi", k, weight)),
        (-1, memory_effect(horizon, rate, "omitted", "average", 0.0, weight)),
    )


def transfer_interaction(horizon, rate, k, weight):
    """Difference between the added- and omitted-prerequisite cases of the GI-minus-averaging memory effect."""
    return combine(
        (1, memory_effect(horizon, rate, "added", "gi", k, weight)),
        (-1, memory_effect(horizon, rate, "added", "average", 0.0, weight)),
        (-1, memory_effect(horizon, rate, "omitted", "gi", k, weight)),
        (1, memory_effect(horizon, rate, "omitted", "average", 0.0, weight)),
    )


def case_interaction(horizon, rate, k, weight, reset, learners):
    return combine(
        (1, outcome(horizon, rate, "added", "gi", k, weight, reset, learners)),
        (-1, outcome(horizon, rate, "added", "average", 0.0, weight, reset, learners)),
        (-1, outcome(horizon, rate, "omitted", "gi", k, weight, reset, learners)),
        (1, outcome(horizon, rate, "omitted", "average", 0.0, weight, reset, learners)),
    )


def gi_minus_average(horizon, rate, case, k, weight, reset, learners):
    name = f"GI_minus_avg_{config_id('gi', k, weight, reset)}_{cell_name(horizon, rate, case)}_C{learners}"
    terms = combine(
        (1, outcome(horizon, rate, case, "gi", k, weight, reset, learners)),
        (-1, outcome(horizon, rate, case, "average", 0.0, weight, reset, learners)),
    )
    return dict(id=name, terms=terms)


def registry():
    families = {
        "A": [dict(id="D_H18_r0.05_k2_DW0.25", terms=gi_minus_average_memory(18, 0.05, 2.0, 0.25), test="greater")],
        "B": [
            dict(id=f"T_H{h}_r{r:g}_k2_DW0.25", terms=transfer_interaction(h, r, 2.0, 0.25), test="two_sided")
            for h, r in SETTINGS
            if (h, r) != (18, 0.05)
        ],
        "C": [
            dict(
                id=f"dose_H{h}_r{r:g}_k{k:g}",
                terms=combine((1, transfer_interaction(h, r, k, 0.25)), (-1, transfer_interaction(h, r, 2.0, 0.25))),
                test="two_sided",
            )
            for h, r in SETTINGS
            for k in (0.5, 1.0, 4.0)
        ]
        + [
            dict(
                id=f"lookahead_transfer_H{h}_r{r:g}_{case}",
                terms=memory_effect(h, r, case, "lookahead2", 0.0, 0.25),
                test="two_sided",
            )
            for h, r in SETTINGS
            for case in ("added", "omitted")
        ],
        "D": [
            dict(id=f"T_H{h}_r{r:g}_k2_DW0", terms=transfer_interaction(h, r, 2.0, 0.0), test="two_sided")
            for h, r in SETTINGS
        ]
        + [
            dict(
                id=f"T_DW0_minus_DW0.25_H{h}_r{r:g}_k2",
                terms=combine((1, transfer_interaction(h, r, 2.0, 0.0)), (-1, transfer_interaction(h, r, 2.0, 0.25))),
                test="two_sided",
            )
            for h, r in SETTINGS
        ],
    }

    descriptive = [
        dict(id="T_H18_r0.05_k2_DW0.25", terms=transfer_interaction(18, 0.05, 2.0, 0.25)),
        dict(
            id="direct_Jshared_C10_minus_C1_H18_r0.05_k2_DW0.25",
            terms=combine(
                (1, case_interaction(18, 0.05, 2.0, 0.25, False, 10)),
                (-1, case_interaction(18, 0.05, 2.0, 0.25, False, 1)),
            ),
        ),
    ]
    for h, r in SETTINGS:
        for case in ("added", "omitted"):
            for learners in (1, 10):
                for c in CONFIGS:
                    if not c.reset:
                        descriptive.append(
                            dict(
                                id=f"U_{c.id}_{cell_name(h, r, case)}_C{learners}",
                                terms=memory_effect(h, r, case, c.kind, c.k, c.descendant_weight, learners),
                            )
                        )
                for weight, ks in ((0.25, (0.5, 1.0, 2.0, 4.0)), (0.0, (2.0,))):
                    for k in ks:
                        for reset in (False, True):
                            descriptive.append(gi_minus_average(h, r, case, k, weight, reset, learners))
        for weight, ks in ((0.25, (0.5, 1.0, 2.0, 4.0)), (0.0, (2.0,))):
            for k in ks:
                descriptive.append(
                    dict(
                        id=f"R_H{h}_r{r:g}_k{k:g}_DW{weight:g}",
                        terms=combine(
                            (1, case_interaction(h, r, k, weight, True, 10)),
                            (-1, case_interaction(h, r, k, weight, False, 1)),
                        ),
                    )
                )
    diagnostic = dict(
        id="R_H18_r0.05_k2_DW0.25",
        terms=combine(
            (1, case_interaction(18, 0.05, 2.0, 0.25, True, 10)),
            (-1, case_interaction(18, 0.05, 2.0, 0.25, False, 1)),
        ),
    )
    return dict(families=families, descriptive=descriptive, diagnostic=diagnostic)


def terminal_mastery(mastered, learners):
    """Share of mastered skills: first learner, or the mean over the first ``learners`` learners."""
    share = mastered.astype(float) / SKILLS
    return share[..., 0] if learners == 1 else share[..., :learners].mean(-1)


def contrast(mastered, terms):
    """Per-world contrast in percentage points; ``mastered`` has shape (worlds, runs, learners)."""
    value = np.zeros(mastered.shape[0])
    for cell, config, learners, weight in terms:
        value += weight * terminal_mastery(mastered[:, RUN_INDEX[(cell, config)], :], learners)
    return 100 * value
