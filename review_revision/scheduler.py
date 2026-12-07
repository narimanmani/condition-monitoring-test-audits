"""Timed and fixed-cost scheduling for the review experiment."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import random
from time import perf_counter_ns
from typing import Callable

from common import ChangeView, TestSpec, seed
from policies import archived_rank, greedy_rank, pack


@dataclass(frozen=True)
class Policy:
    name: str
    ranking: str
    audit: str | None = None
    reclaim: bool = False


POLICIES = (
    Policy("inherited", "inherited"),
    Policy("recent", "recent"),
    Policy("greedy", "greedy"),
    Policy("random", "random"),
    Policy("duration", "duration"),
    Policy("full_suite", "full_suite"),
    Policy("history_only", "history_only"),
    Policy("selected_only", "dual"),
    Policy("fixed_uniform", "dual", "uniform"),
    Policy("fixed_focused", "dual", "focused"),
    Policy("reclaim_uniform", "dual", "uniform", True),
    Policy("reclaim_focused", "dual", "focused", True),
)
BY_NAME = {policy.name: policy for policy in POLICIES}
AUDIT_COMPARISON = tuple(p for p in POLICIES if p.audit or p.name == "selected_only")


@dataclass(frozen=True)
class Settings:
    reserve: float = 0.22
    focus: float = 0.8
    prior: float = 0.25
    margin: float = 0.025
    cap: int = 1
    stride: int = 4
    budget_fraction: float = 0.50


@dataclass
class History:
    seen: Counter = field(default_factory=Counter)
    failed: Counter = field(default_factory=Counter)
    seen_by_route: Counter = field(default_factory=Counter)
    failed_by_route: Counter = field(default_factory=Counter)
    last_failure: dict = field(default_factory=dict)

    def predict(self, route: str, name: str, prior: float) -> float:
        all_types = (self.failed[name] + 2 * prior) / (self.seen[name] + 2)
        key = (route, name)
        return (self.failed_by_route[key] + 2 * all_types) / (self.seen_by_route[key] + 2)

    def observe(self, view: ChangeView, executions: list[Execution]) -> None:
        for execution in executions:
            if not execution.in_time:
                continue
            name = execution.name
            key = (view.route, name)
            self.seen[name] += 1
            self.seen_by_route[key] += 1
            if execution.failed:
                self.failed[name] += 1
                self.failed_by_route[key] += 1
                self.last_failure[name] = view.index


@dataclass(frozen=True)
class Plan:
    primary: tuple[str, ...]
    audit: tuple[str, ...]
    probabilities: tuple[float, ...]
    continuation: tuple[str, ...]
    base: tuple[str, ...]
    alternative: tuple[str, ...]
    action: str
    score_delta: float | None
    reserve_ns: int
    audit_pool: int
    focus_pool: int
    rank_ns: int
    planning_ns: int


@dataclass(frozen=True)
class Execution:
    name: str
    stage: str
    failed: bool
    in_time: bool
    duration_ns: int
    finish_ns: int


def scheduled_rankings(
    policy: Policy, view: ChangeView, specs: list[TestSpec], cost: dict[str, int], history: History,
    settings: Settings, draw_seed: int, ranking_cache: tuple[list[str], list[str]] | None,
) -> tuple[list[str], list[str]]:
    ranking = policy.ranking
    if ranking in ("dual", "inherited", "greedy"):
        if ranking_cache is not None:
            inherited, greedy = ranking_cache
        else:
            inherited = archived_rank(view, specs)[0] if ranking != "greedy" else []
            greedy = greedy_rank(view, specs, cost) if ranking != "inherited" else []
        return (greedy, []) if ranking == "greedy" else (inherited, greedy if ranking == "dual" else [])
    if ranking == "duration":
        return sorted(cost, key=lambda name: (cost[name], name)), []
    if ranking == "recent":
        return sorted(cost, key=lambda name: (-history.last_failure.get(name, -1), cost[name], name)), []
    if ranking == "history_only":
        return sorted(cost, key=lambda name: (-history.predict(view.route, name, settings.prior), cost[name], name)), []
    names = [test.name for test in specs]
    if ranking == "random":
        random.Random(seed("revision random selection", draw_seed, view.case)).shuffle(names)
    return names, []


def audit_draws(
    pool: list[str], disagreements: set[str], cost: dict[str, int], remaining: int,
    weight: float, cap: int, rng: random.Random,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    chosen, probabilities = [], []
    for _ in range(cap):
        eligible = [name for name in pool if name not in chosen and cost[name] <= remaining]
        if not eligible:
            break
        focus = [name for name in eligible if name in disagreements]
        effective_weight = weight if focus else 0
        draw = rng.choice(focus if rng.random() < effective_weight else eligible)
        probability = (1 - effective_weight) / len(eligible)
        if draw in focus:
            probability += effective_weight / len(focus)
        chosen.append(draw)
        probabilities.append(probability)
        remaining -= cost[draw]
    return tuple(chosen), tuple(probabilities)


def make_plan(
    policy: Policy, view: ChangeView, specs: list[TestSpec], cost: dict[str, int], history: History,
    budget: int, settings: Settings, checkpoint: bool, draw_seed: int,
    ranking_cache: tuple[list[str], list[str]] | None = None,
    calibrated_overhead: tuple[int, int] | None = None,
) -> Plan:
    start = perf_counter_ns()
    rank, alternative = scheduled_rankings(
        policy, view, specs, cost, history, settings, draw_seed, ranking_cache,
    )
    rank_ns = perf_counter_ns() - start
    reserved = round(budget * settings.reserve) if policy.audit and not checkpoint else 0
    pack_elapsed = sum(calibrated_overhead) if calibrated_overhead is not None else perf_counter_ns() - start
    capacity = max(0, budget - reserved - pack_elapsed)
    primary_base = rank if policy.ranking == "full_suite" else pack(rank, cost, capacity)
    primary_other = pack(alternative, cost, capacity)
    first, second = set(primary_base), set(primary_other)
    disagreement = first ^ second if policy.ranking == "dual" else set()
    delta = None
    choose_other = False
    if policy.ranking == "dual":
        delta = sum(history.predict(view.route, name, settings.prior) for name in sorted(second - first))
        delta -= sum(history.predict(view.route, name, settings.prior) for name in sorted(first - second))
        choose_other = bool(primary_other and history.seen and delta > settings.margin)
    chosen = primary_other if choose_other else primary_base
    chosen_order = alternative if choose_other else rank
    pool = sorted(name for name in cost if name not in chosen and cost[name] <= reserved)
    audit, probability = (), ()
    if pool:
        audit, probability = audit_draws(
            pool, disagreement, cost, reserved,
            settings.focus if policy.audit == "focused" else 0,
            settings.cap, random.Random(seed("revision audit draw", draw_seed, view.case)),
        )
    continuation = tuple(chosen_order) if policy.reclaim and not checkpoint else ()
    planning_ns = perf_counter_ns() - start - rank_ns
    if calibrated_overhead is not None:
        rank_ns, planning_ns = calibrated_overhead
    return Plan(
        tuple(chosen), audit, probability, continuation, tuple(primary_base), tuple(primary_other),
        "alternative" if choose_other else "base", delta, reserved, len(pool),
        len(disagreement.intersection(pool)), rank_ns, planning_ns,
    )


def execute(
    plan: Plan, policy: Policy, cost: dict[str, int], budget: int, run_test: Callable[[str], bool],
    *, modeled: bool,
) -> tuple[list[Execution], int]:
    start = perf_counter_ns()
    elapsed = plan.rank_ns + plan.planning_ns
    overhead = elapsed
    observed = []
    attempted = set()

    def current_ns() -> int:
        return elapsed if modeled else overhead + perf_counter_ns() - start

    for stage, names in (("primary", plan.primary), ("audit", plan.audit), ("continuation", plan.continuation)):
        cutoff = budget
        if stage == "primary":
            cutoff -= plan.reserve_ns
        elif stage == "audit":
            cutoff = min(cutoff, current_ns() + plan.reserve_ns)
        for name in names:
            if name in attempted:
                continue
            if policy.ranking != "full_suite" and current_ns() + cost[name] > cutoff:
                continue
            test_start = perf_counter_ns()
            failed = run_test(name)
            duration = cost[name] if modeled else perf_counter_ns() - test_start
            elapsed += duration
            finish = current_ns()
            attempted.add(name)
            observed.append(Execution(name, stage, failed, finish <= cutoff, duration, finish))
    return observed, current_ns()


def model_oracle(
    failed: set[str], specs: dict[str, TestSpec], cost: dict[str, int], budget: int,
) -> int:
    """Optimize distinct defects with zero overhead and full current verdicts."""
    cheapest = {}
    for name in failed:
        item = specs[name].item
        cheapest[item] = min(cost[name], cheapest.get(item, cost[name]))
    detected = 0
    for duration in sorted(cheapest.values()):
        if duration > budget:
            break
        detected += 1
        budget -= duration
    return detected
