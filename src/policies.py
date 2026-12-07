from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from time import perf_counter_ns

from common import ChangeView, TestSpec, Verdict, digest, seed
from app.config import TraceSelectConfig
from trace_select.impact_agents import AgentConsensusPredictor, ImpactAgentContext
from trace_select.models import DriftEvent, TestCase

WEIGHTS = {"structural": .14, "direct_document": .18, "semantic": .28, "retrieval": .28, "risk": .12}
METHODS = ("saner_scoring", "recent_failure", "greedy_artifacts", "selected_only",
           "uniform_audit", "focused_audit", "focused_stage")
LEARNERS = frozenset(("selected_only", "uniform_audit", "focused_audit", "focused_stage"))
AUDITORS = frozenset(("uniform_audit", "focused_audit", "focused_stage"))


@dataclass
class History:
    observed: int = 0
    total: Counter = field(default_factory=Counter)
    faults: Counter = field(default_factory=Counter)
    route_total: Counter = field(default_factory=Counter)
    route_faults: Counter = field(default_factory=Counter)
    recent_failure: dict[str, int] = field(default_factory=dict)
    miss_location: Counter = field(default_factory=Counter)

    def estimate(self, route: str, test: str) -> float:
        global_rate = (0.5 + self.faults[test]) / (2.0 + self.total[test])
        return (2.0 * global_rate + self.route_faults[route, test]) / (2.0 + self.route_total[route, test])

    def update(self, view: ChangeView, record: dict) -> None:
        for execution in record["executed"]:
            if not execution["in_time"]:
                continue
            name = execution["test"]
            self.observed += 1
            self.total[name] += 1
            self.route_total[view.route, name] += 1
            if execution["fault"]:
                self.faults[name] += 1
                self.route_faults[view.route, name] += 1
                self.recent_failure[name] = view.index
                if execution["kind"] == "audit":
                    stage = location(name, record["decision"]["shortlist"])
                    self.miss_location[view.route, stage] += 1

    def dominant(self, route: str) -> str | None:
        choices = [(self.miss_location[route, stage], stage)
                   for stage in ("outside_shortlist", "below_cutoff")]
        count, stage = max(choices)
        return stage if count else None


def location(test: str, shortlist: list[str] | tuple[str, ...]) -> str:
    return "below_cutoff" if test in shortlist else "outside_shortlist"


def visible_links(view: ChangeView) -> set[str]:
    return {f"key_{key}" for key in view.declared} | {f"profile_{view.group}"}


def archived_rank(view: ChangeView, specs: list[TestSpec]) -> tuple[list[str], list[str]]:
    tests = [TestCase(
        test_id=spec.name, query=f"How does {spec.item} {spec.description} affect {spec.group}?",
        intent="fact_based_qa", risk=1 + seed("risk", spec.name) % 5,
        dependencies=["index", *spec.links], oracle_type="independent_assertion",
        expected_properties=[], metadata={"source_documents": list(spec.links),
                                          "topic": spec.description,
                                          "reference_keywords": [spec.item, spec.group]})
             for spec in specs]
    links = visible_links(view)
    previous = {link: f"Approved {link} configuration." for link in sorted(links)}
    current = {link: f"Revised {view.route} specification for {link}." for link in sorted(links)}
    context = ImpactAgentContext(
        tests=tests, drift_events=[DriftEvent("index", .7, {"changed_document_ids": sorted(links)})],
        changed_document_ids=links, previous_docs=previous, current_docs=current,
        cycle_index=view.index, budget_k=len(specs))
    result = AgentConsensusPredictor("saner", TraceSelectConfig(top_k_docs=1), WEIGHTS, .36,
                                     len(specs), True).predict(context)
    ranked = list(result.ranked_test_ids)
    known = set(ranked)
    fallback = sorted((spec.name for spec in specs if spec.name not in known),
                      key=lambda name: (-result.per_test_scores.get(name, 0.0), name))
    return ranked + fallback, result.candidate_test_ids


def greedy_rank(view: ChangeView, specs: list[TestSpec], cost: dict[str, int]) -> list[str]:
    uncovered = visible_links(view)
    links = {spec.name: set(spec.links) for spec in specs}
    remaining = set(links)
    ranking = []
    while remaining and uncovered:
        def score(name: str) -> tuple:
            return (-len(links[name] & uncovered) / cost[name], cost[name], name)
        best = min(remaining, key=score)
        gain = uncovered & links[best]
        if not gain:
            break
        ranking.append(best)
        remaining.remove(best)
        uncovered.difference_update(gain)
    ranking.extend(sorted(remaining, key=lambda name: (cost[name], name)))
    return ranking


def pack(ranking: list[str], cost: dict[str, int], capacity: int) -> list[str]:
    result = []
    for name in ranking:
        if cost[name] <= capacity:
            result.append(name)
            capacity -= cost[name]
    return result


@dataclass(frozen=True)
class Decision:
    primary: list[str]
    base: list[str]
    alternative: list[str]
    audit: str | None
    audit_pool_size: int
    focus_pool_size: int
    audit_draw_probability: float | None
    shortlist: list[str]
    method: str
    action: str
    expected_delta: float | None
    prior_observations: int
    dominant_miss: str | None
    stage_blocked: bool
    audit_reserved_ns: int
    planned_primary_cost_ns: int
    suitable_disagreements: int
    actual_ranking_ns: int = 0


def decide(method: str, view: ChangeView, specs: list[TestSpec], cost: dict[str, int],
           history: History, budget: int, config: dict, repeat: int, checkpoint: bool) -> Decision:
    start = perf_counter_ns()
    reserve = round(budget * config["audit_time_fraction"]) if method in AUDITORS and not checkpoint else 0
    shortlist = []
    base_rank, other_rank = [], []
    if method in LEARNERS or method == "saner_scoring":
        base_rank, shortlist = archived_rank(view, specs)
    if method in LEARNERS or method == "greedy_artifacts":
        other_rank = greedy_rank(view, specs, cost)
    if method == "recent_failure":
        base_rank = sorted(cost, key=lambda name: (-history.recent_failure.get(name, -1), cost[name], name))
    if method == "greedy_artifacts":
        base_rank, other_rank = other_rank, []
    capacity = max(0, budget - reserve - (perf_counter_ns() - start))
    base = pack(base_rank, cost, capacity)
    alternative = pack(other_rank, cost, capacity)
    chosen, action, delta, dominant, blocked = base, "base", None, None, False
    diff = set(base) ^ set(alternative) if method in LEARNERS else set()
    if method in LEARNERS:
        added = set(alternative) - set(base)
        dropped = set(base) - set(alternative)
        delta = (sum(history.estimate(view.route, name) for name in sorted(added)) -
                 sum(history.estimate(view.route, name) for name in sorted(dropped)))
        dominant = history.dominant(view.route) if method == "focused_stage" else None
        wants_alternative = bool(alternative and history.observed and delta > config["base_action_margin"])
        blocked = bool(wants_alternative and dominant and
                       all(location(name, shortlist) != dominant for name in added))
        if wants_alternative and not blocked:
            chosen, action = alternative, "alternative"

    available = sorted(name for name in cost if name not in chosen and cost[name] <= reserve)
    focus = [name for name in available if name in diff]
    audit, probability = None, None
    if available:
        rng = random.Random(seed("audit draw", view.case, repeat))
        weight = config["focused_draw_weight"] if method in {"focused_audit", "focused_stage"} and focus else 0.0
        audit = rng.choice(focus if rng.random() < weight else available)
        probability = (1 - weight) / len(available)
        if audit in focus:
            probability += weight / len(focus)

    return Decision(chosen, base, alternative, audit, len(available), len(focus), probability,
                    shortlist, method, action, delta, history.observed, dominant, blocked,
                    reserve, sum(cost[name] for name in chosen), len(diff),
                    perf_counter_ns() - start)


def execute(decision: Decision, specs: dict[str, TestSpec], runner, budget: int,
            cost: dict[str, int]) -> dict:
    payload = asdict(decision)
    result = {"decision": payload, "decision_sha256": digest(payload), "executed": []}
    test_start = perf_counter_ns()
    stages = (("primary", decision.primary), ("audit", [decision.audit] if decision.audit else []))
    for kind, names in stages:
        used_at_start = decision.actual_ranking_ns + perf_counter_ns() - test_start
        limit = (budget - decision.audit_reserved_ns if kind == "primary"
                 else min(budget, used_at_start + decision.audit_reserved_ns))
        for name in names:
            used = decision.actual_ranking_ns + perf_counter_ns() - test_start
            if used + cost[name] > limit:
                continue
            start = perf_counter_ns()
            verdict: Verdict = runner(specs[name])
            duration = perf_counter_ns() - start
            finish = decision.actual_ranking_ns + perf_counter_ns() - test_start
            result["executed"].append({"test": name, "kind": kind, "fault": verdict.failed,
                                       "runtime_ns": duration, "finish_ns": finish,
                                       "in_time": finish <= limit})
    result["charged_ns"] = decision.actual_ranking_ns + perf_counter_ns() - test_start
    result["overrun_ns"] = max(0, result["charged_ns"] - budget)
    return result
