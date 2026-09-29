"""Adaptive instruction over six binary skills under an uncertain prerequisite graph.

A learner's hidden state is the set of mastered skills (64 states). Teaching skill ``a`` produces a
response that is correct with probability 0.15 + 0.75 * mastered(a); an unmastered skill is learned
with probability ``rate_a`` if all its true prerequisites are mastered. The tutor keeps a joint belief
over the four candidate graphs and the learner's state and chooses the action with the highest value.
Graph beliefs can be carried over to the next learner ("shared") or reset to the prior ("reset").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SKILLS = 6
STATES = 2**SKILLS
LEARNERS = 10
MAX_HORIZON = 36
STATE_BITS = ((np.arange(STATES)[:, None] >> np.arange(SKILLS)) & 1).astype(float)
EMISSION = 0.15 + 0.75 * STATE_BITS

BASE_EDGES = [(0, 2), (1, 3), (2, 4), (3, 5)]
GRAPHS = [BASE_EDGES + ([(1, 4)] if i & 1 else []) + ([(0, 3)] if i & 2 else []) for i in range(4)]

INITIAL_STATE = np.zeros(STATES)
for _state in range(4):
    INITIAL_STATE[_state] = 0.2 ** _state.bit_count() * 0.8 ** (2 - _state.bit_count())


@dataclass(frozen=True)
class Cell:
    horizon: int
    rate: float
    case: str

    @property
    def name(self):
        return f"H{self.horizon}_r{self.rate:g}_{self.case}"

    @property
    def truth(self):
        """Index of the true graph; in the "added" case the expert graph has an extra edge."""
        return 0 if self.case == "added" else 1

    @property
    def expert(self):
        return 1 if self.case == "added" else 0

    def prior(self):
        return np.array([0.7 if g == self.expert else 0.1 for g in range(len(GRAPHS))])


@dataclass(frozen=True)
class Policy:
    kind: str
    k: float = 0.0
    descendant_weight: float = 0.25
    reset: bool = False

    @property
    def id(self):
        bonus = f"_k{self.k:g}" if self.kind == "gi" else ""
        return f"{'reset_' if self.reset else ''}{self.kind}{bonus}_dw{self.descendant_weight:g}"


@dataclass(frozen=True)
class Model:
    acquisition: np.ndarray
    reward: np.ndarray
    expected_reward: np.ndarray
    two_step: np.ndarray


def closure(edges):
    reach = np.zeros((SKILLS, SKILLS), bool)
    for u, v in edges:
        reach[u, v] = True
    for j in range(SKILLS):
        reach |= reach[:, j, None] & reach[None, j, :]
    return reach


def ready(state, edges):
    allowed = np.ones((len(state), SKILLS), bool)
    for u, v in edges:
        allowed[:, v] &= state[:, u].astype(bool)
    return allowed


def build_model(rate, descendant_weight):
    """Acquisition probabilities and rewards; a skill's reward grows with its number of descendants."""
    rates = np.array([0.35, rate, 0.35, 0.35, 0.35, 0.35])
    acquisition = np.array([ready(STATE_BITS, g) * (1 - STATE_BITS) * rates for g in GRAPHS])
    weights = np.array([1 + descendant_weight * closure(g).sum(1) for g in GRAPHS])
    reward = acquisition * weights[:, None, :]
    future = np.zeros((len(GRAPHS), STATES, SKILLS, 2, SKILLS))
    for a in range(SKILLS):
        after = np.arange(STATES) | (1 << a)
        next_reward = reward * (1 - acquisition[:, :, a, None]) + reward[:, after, :] * acquisition[:, :, a, None]
        for y in range(2):
            likelihood = EMISSION[:, a] if y else 1 - EMISSION[:, a]
            future[:, :, a, y, :] = next_reward * likelihood[None, :, None]
    return Model(
        acquisition=acquisition,
        reward=reward,
        expected_reward=np.ascontiguousarray(reward.reshape(-1, SKILLS)),
        two_step=np.ascontiguousarray(future.reshape(-1, SKILLS * 2 * SKILLS)),
    )


def update_belief(belief, actions, correct, acquisition):
    """Bayes update on the observed response, then the learning transition of the taught skill."""
    out = np.empty_like(belief)
    for action in range(SKILLS):
        rows = np.where(actions == action)[0]
        if not len(rows):
            continue
        likelihood = np.where(
            correct[rows, None, None], EMISSION[None, None, :, action], 1 - EMISSION[None, None, :, action]
        )
        posterior = belief[rows] * likelihood
        posterior /= posterior.sum((1, 2))[:, None, None]
        flow = posterior * acquisition[None, :, :, action]
        after = posterior - flow
        source = np.where(STATE_BITS[:, action] == 0)[0]
        after[:, :, source | (1 << action)] += flow[:, :, source]
        out[rows] = after
    return out


def binary_entropy(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def graph_entropy(graph_belief):
    return -(graph_belief * np.log(np.maximum(graph_belief, 1e-300))).sum(1)


def action_values(belief, model, policy, remaining):
    """Expected immediate reward, plus a two-step lookahead or a graph-information bonus."""
    n = len(belief)
    flat = belief.reshape(n, -1)
    value = flat @ model.expected_reward
    if policy.kind == "lookahead2" and remaining >= 2:
        return value + (flat @ model.two_step).reshape(n, SKILLS, 2, SKILLS).max(3).sum(2)
    if policy.kind == "gi":
        graph = belief.sum(2)
        conditional = np.einsum("ngs,sa->nga", belief, EMISSION) / np.maximum(graph[:, :, None], 1e-300)
        marginal = (graph[:, :, None] * conditional).sum(1)
        information = np.maximum(0, binary_entropy(marginal) - (graph[:, :, None] * binary_entropy(conditional)).sum(1))
        return value + policy.k * information
    return value


def generate_worlds(base, start, stop):
    """Exogenous uniforms for worlds ``start..stop-1``; world ``w`` uses SeedSequence([base, w])."""
    n = stop - start
    worlds = dict(
        initial=np.zeros((n, LEARNERS, SKILLS), np.int8),
        response=np.empty((n, LEARNERS, MAX_HORIZON, SKILLS)),
        learning=np.empty((n, LEARNERS, MAX_HORIZON, SKILLS)),
        ties=np.empty((n, LEARNERS, MAX_HORIZON, SKILLS)),
    )
    for i, w in enumerate(range(start, stop)):
        rng = np.random.default_rng(np.random.SeedSequence([base, w]))
        worlds["initial"][i, :, :2] = rng.random((LEARNERS, 2)) < 0.2
        worlds["response"][i] = rng.random((LEARNERS, MAX_HORIZON, SKILLS))
        worlds["learning"][i] = rng.random((LEARNERS, MAX_HORIZON, SKILLS))
        worlds["ties"][i] = rng.random((LEARNERS, MAX_HORIZON, SKILLS))
    return worlds


def teach_learner(graph_belief, state, response, learning, ties, model, policy, horizon, rate, truth_edges):
    """One learner for a batch of worlds; returns the graph belief after the learner and the final state."""
    n = len(state)
    rows = np.arange(n)
    rates = np.array([0.35, rate, 0.35, 0.35, 0.35, 0.35])
    belief = graph_belief[:, :, None] * INITIAL_STATE[None, None, :]
    for t in range(horizon):
        actions = np.argmax(action_values(belief, model, policy, horizon - t) + ties[:, t, :] * 1e-12, axis=1)
        before = state[rows, actions].copy()
        true_ready = ready(state, truth_edges)
        correct = response[:, t, :][rows, actions] < (0.15 + 0.75 * before)
        learned = (before == 0) & (learning[:, t, :][rows, actions] < rates[actions] * true_ready[rows, actions])
        state[rows, actions] |= learned
        belief = update_belief(belief, actions, correct, model.acquisition)
    return belief.sum(2), state


def run_cohort(worlds, cell, policy, truth_edges=None):
    """Teach ten learners in sequence. Records are per world and learner position."""
    n = len(worlds["initial"])
    truth_edges = GRAPHS[cell.truth] if truth_edges is None else truth_edges
    prior = cell.prior()
    model = build_model(cell.rate, policy.descendant_weight)
    graph_belief = np.broadcast_to(prior, (n, len(GRAPHS))).copy()
    records = dict(
        mastered=np.zeros((n, LEARNERS), np.int8),
        truth_before=np.zeros((n, LEARNERS)),
        truth_after=np.zeros((n, LEARNERS)),
        entropy_before=np.zeros((n, LEARNERS)),
        entropy_after=np.zeros((n, LEARNERS)),
        belief_before=np.zeros((n, LEARNERS, len(GRAPHS))),
    )
    for j in range(LEARNERS):
        if policy.reset:
            graph_belief = np.broadcast_to(prior, (n, len(GRAPHS))).copy()
        records["belief_before"][:, j] = graph_belief
        records["truth_before"][:, j] = graph_belief[:, cell.truth]
        records["entropy_before"][:, j] = graph_entropy(graph_belief)
        graph_belief, state = teach_learner(
            graph_belief,
            worlds["initial"][:, j, :].copy(),
            worlds["response"][:, j],
            worlds["learning"][:, j],
            worlds["ties"][:, j],
            model,
            policy,
            cell.horizon,
            cell.rate,
            truth_edges,
        )
        records["mastered"][:, j] = state.sum(1)
        records["truth_after"][:, j] = graph_belief[:, cell.truth]
        records["entropy_after"][:, j] = graph_entropy(graph_belief)
    return records
