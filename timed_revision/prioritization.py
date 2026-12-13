"""Prioritization and audit placement for the paired timed experiment."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from random import Random
from time import perf_counter_ns

from common import seed
from policies import archived_rank, greedy_rank, pack
from scheduler import History, audit_draws


@dataclass(frozen=True)
class Policy:
    name: str
    ranking: str
    audit: str = ""
    feedback: str = "overall"


POLICIES = (
    Policy("dual_primary", "dual"),
    Policy("dual_uniform", "dual", "uniform"),
    Policy("dual_focused", "dual", "focused"),
    Policy("dual_phase", "dual", "focused", "phase"),
    Policy("greedy", "greedy"),
    Policy("greedy_uniform", "greedy", "uniform"),
    Policy("greedy_focused", "greedy", "focused"),
    Policy("inherited", "inherited"),
    Policy("inherited_uniform", "inherited", "uniform"),
    Policy("inherited_focused", "inherited", "focused"),
    Policy("retecs", "retecs"),
)
BY_NAME = {policy.name: policy for policy in POLICIES}
STRONGEST = {"monitoring": "greedy", "document": "inherited"}


def conditions(subject):
    strongest = STRONGEST[subject]
    median = ("dual_primary", "dual_focused", strongest, f"{strongest}_focused")
    return [(name, budget, method) for budget in ("absolute", "relative")
            for method, policies in (
                ("p95", BY_NAME), ("p50", median), ("admission_only", median[:2]),
            ) for name in policies]


class Tableau:
    """Tabular RETECS with cycle-index recency and test-failure rewards."""

    def __init__(self):
        self.rewards = {}
        self.observations = defaultdict(int)
        self.last_run = defaultdict(int)
        self.verdicts = defaultdict(list)
        self.epsilon = 0.2

    @staticmethod
    def group(value, low, high):
        if high == low:
            return 0
        fraction = (high - value) / (high - low)
        return 2 if fraction > 0.66 else int(fraction > 0.33)

    def priorities(self, names, costs, rng):
        low, high = min(costs.values()), max(costs.values())
        oldest, newest = min(self.last_run[name] for name in names), max(self.last_run[name] for name in names)
        actions = {}
        for name in names:
            previous = self.verdicts[name][:4]
            state = (
                self.group(costs[name], low, high),
                self.group(self.last_run[name], oldest, newest),
                *previous, *(1 for _ in range(4 - len(previous))),
            )
            values = [self.rewards.get((state, action), 5.0) for action in range(25)]
            if rng.random() < self.epsilon:
                action = rng.randrange(25)
            else:
                best = max(values)
                action = rng.choice([i for i, score in enumerate(values) if score == best])
            actions[name] = (state, action)
        order = sorted(names, key=lambda name: (-actions[name][1], rng.random()))
        return order, actions

    def observe(self, cycle, actions, verdicts):
        for name, key in actions.items():
            reward = float(verdicts.get(name, False))
            self.observations[key] += 1
            old = self.rewards.get(key, 5.0)
            self.rewards[key] = old + (reward - old) / self.observations[key]
            if name in verdicts:
                self.last_run[name] = cycle
                self.verdicts[name].insert(0, int(not verdicts[name]))
                del self.verdicts[name][4:]
        self.epsilon = 0.1 + 0.99 * (self.epsilon - 0.1)


@dataclass
class Learner:
    scores: History
    tableau: Tableau | None

    @classmethod
    def start(cls, name):
        return cls(History(), Tableau() if name == "retecs" else None)


@dataclass(frozen=True)
class Plan:
    primary: tuple[str, ...]
    audit: tuple[str, ...]
    continuation: tuple[str, ...]
    alternative: bool
    reserve_ns: int
    rank_ns: int
    planning_ns: int
    eligible_audits: int
    disagreement_audits: int


def make_plan(policy, view, specs, costs, ranking_costs, learner, clock, design, checkpoint, rng):
    block_start = perf_counter_ns()
    ranker = "dual" if checkpoint else policy.ranking
    audit_mode = "" if checkpoint else policy.audit
    scores = learner.scores
    actions = {}
    inherited, greedy = [], []
    if ranker in ("dual", "inherited") or (ranker == "greedy" and audit_mode == "focused"):
        inherited = archived_rank(view, specs)[0]
        clock.check()
    if ranker in ("dual", "greedy") or (ranker == "inherited" and audit_mode == "focused"):
        greedy = greedy_rank(view, specs, ranking_costs)
        clock.check()
    if ranker == "retecs":
        order, actions = learner.tableau.priorities([test.name for test in specs], ranking_costs, rng)
        other = []
    elif ranker == "greedy":
        order, other = greedy, inherited
    else:
        order, other = inherited, greedy

    packed_at = perf_counter_ns()
    reserve = round(clock.budget * design["audit_reserve"]) if audit_mode else 0
    elapsed = packed_at - clock.start
    capacity = max(0, clock.admission_limit - reserve - elapsed)
    first, second = pack(order, costs, capacity), pack(other, costs, capacity)
    first_set, second_set = set(first), set(second)
    switch = False
    if ranker == "dual" and second and scores.seen:
        prior = design["history_prior"]
        delta = sum(scores.predict(view.route, name, prior) for name in sorted(second_set - first_set))
        delta -= sum(scores.predict(view.route, name, prior) for name in sorted(first_set - second_set))
        switch = delta > design["switch_margin"]
    primary, continuation = (second, other) if switch else (first, order)
    disagreement = first_set ^ second_set if audit_mode == "focused" else set()
    selected = set(primary)
    eligible = sorted(name for name in costs if name not in selected and costs[name] <= reserve)
    picks, _ = audit_draws(eligible, disagreement, costs, reserve,
                           design["audit_weight"] if audit_mode == "focused" else 0.0, 1,
                           Random(seed("timed audit draw", design["audit_seed"], view.case)))
    clock.check()
    return Plan(tuple(primary), picks, tuple(continuation), switch, reserve,
                packed_at - block_start, perf_counter_ns() - packed_at,
                len(eligible), len(disagreement.intersection(eligible))), actions
