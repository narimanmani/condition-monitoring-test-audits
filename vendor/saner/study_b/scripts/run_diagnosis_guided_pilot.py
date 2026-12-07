#!/usr/bin/env python3
"""Diagnosis-guided selection pilot for the TRACE-SELECT legacy artifact.

This script is deliberately implemented as a post-processing experiment over
frozen prediction artifacts. It does not modify the legacy implementation.

Scientific scope:
- matched-cardinality comparisons at K in {15, 30, 45};
- behavioral-impact proxy labels from the legacy benchmark;
- chronological history only for adaptive policies;
- no current-transition ground truth is used to select an action;
- current ground truth is used only for evaluation and an explicitly labeled
  offline oracle-action upper bound.

The results are a controlled surrogate pilot, not evidence from independent
real software projects or human-confirmed regressions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence

COMPONENTS = {
    "structural": "structural_impact_agent",
    "document": "direct_document_agent",
    "semantic": "semantic_link_agent",
    "retrieval": "retrieval_sensitivity_agent",
    "risk": "risk_context_agent",
}

PREDICTION_FILES = {
    "agent": "agent_consensus.json",
    "no_critic": "agent_consensus_no_critic.json",
    "graph": "agent_graph.json",
    "structural": "structural_cdm.json",
    "document": "direct_document_only.json",
    "semantic": "semantic_only.json",
    "retrieval": "retrieval_only.json",
    "risk": "risk_only.json",
    "monolithic": "monolithic_fusion.json",
    "domain_adaptive": "domain_adaptive_fusion.json",
}

ACTION_ORDER = [
    "no_change",
    "admission_expansion",
    "critic_restraint",
    "use_graph",
    "preserve_structural",
    "preserve_document",
    "preserve_semantic",
    "preserve_retrieval",
    "preserve_risk",
]

# Equal counts are resolved by these explicit orders, never set iteration.
STAGE_ORDER = ["not_admitted", "critic_harm", "eligible_below_cutoff"]
SIGNAL_ORDER = list(COMPONENTS)

METHOD_ORDER = [
    "agent_backfill",
    "legacy_graph",
    "artifact_router",
    "diagnosis_blind",
    "diagnosis_guided",
    "diagnosis_guided_delay1",
    "diagnosis_guided_validated",
    "diagnosis_guided_validated_delay1",
    "history_replay",
    "route_only_replay",
    "stage_only_replay",
    "route_stage_replay",
    "oracle_best_action",
]


@dataclass(frozen=True)
class Transition:
    domain: str
    cycle: int
    changed_ids: tuple[str, ...]
    route: str
    impacted: frozenset[str]
    predictions: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class SelectionResult:
    ids: tuple[str, ...]
    action: str


@dataclass(frozen=True)
class ReplayDecision:
    action: str
    audit: Mapping[str, Any]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


def minmax(values: Mapping[str, float], universe: Sequence[str]) -> dict[str, float]:
    raw = [float(values.get(test_id, 0.0)) for test_id in universe]
    if not raw:
        return {}
    lo, hi = min(raw), max(raw)
    if math.isclose(lo, hi):
        return {test_id: 0.0 for test_id in universe}
    return {test_id: (float(values.get(test_id, 0.0)) - lo) / (hi - lo) for test_id in universe}


def sort_by_score(scores: Mapping[str, float], universe: Sequence[str]) -> list[str]:
    return sorted(universe, key=lambda test_id: (float(scores.get(test_id, 0.0)), test_id), reverse=True)


def complete_selection(preferred: Iterable[str], k: int, universe: Sequence[str], *, fallback: Iterable[str] = ()) -> list[str]:
    """Keep priority order while returning min(K, N) distinct valid IDs."""
    if k < 0:
        raise ValueError("Selection budget must be nonnegative")
    allowed = set(universe)
    ranked = unique(test_id for test_id in [*preferred, *fallback, *universe] if test_id in allowed)
    return ranked[: min(k, len(allowed))]


def classify_route(domain: str, changed_ids: Sequence[str]) -> str:
    text = " ".join(changed_ids).lower().replace("_", " ")
    if any(token in text for token in ["workflow", "pipeline", "policy", "secret", "observability", "build", "deployment"]):
        return "workflow_policy"
    if any(token in text for token in ["service", "contract", "endpoint", "openapi"]):
        return "service_contract"
    if any(token in text for token in ["prompt", "index", "retrieval"]):
        return "retrieval_prompt"
    if domain == "nutrosal_rag":
        return "document_corpus"
    if domain == "microservice_app":
        return "service_contract"
    if domain == "cicd_pipeline":
        return "workflow_policy"
    return "mixed"


def routed_components(route: str) -> tuple[str, ...]:
    return {
        "document_corpus": ("semantic", "document", "retrieval"),
        "retrieval_prompt": ("retrieval", "semantic", "document"),
        "service_contract": ("document", "structural"),
        "workflow_policy": ("structural", "document", "risk"),
        "mixed": ("structural", "document", "semantic", "retrieval", "risk"),
    }.get(route, ("structural", "document", "semantic", "retrieval", "risk"))


def component_score_maps(transition: Transition) -> tuple[list[str], dict[str, dict[str, float]]]:
    agent = transition.predictions["agent"]
    base_scores = {str(k): float(v) for k, v in agent.get("per_test_scores", {}).items()}
    universe = sorted(base_scores)
    raw_components = agent.get("component_scores", {})
    normalized: dict[str, dict[str, float]] = {}
    for short_name, source_name in COMPONENTS.items():
        source = raw_components.get(source_name, {})
        normalized[short_name] = minmax({str(k): float(v) for k, v in source.items()}, universe)
    normalized["base"] = minmax(base_scores, universe)
    return universe, normalized


def top_k_from_prediction(prediction: Mapping[str, Any], k: int, universe: Sequence[str], *, fill_scores: Mapping[str, float] | None = None) -> list[str]:
    fallback = sort_by_score(fill_scores, universe) if fill_scores is not None else universe
    return complete_selection(prediction.get("ranked_test_ids", []), k, universe, fallback=fallback)


def base_selection(transition: Transition, k: int) -> list[str]:
    universe, scores = component_score_maps(transition)
    return top_k_from_prediction(transition.predictions["agent"], k, universe, fill_scores=scores["base"])


def graph_selection(transition: Transition, k: int) -> list[str]:
    universe, _ = component_score_maps(transition)
    return top_k_from_prediction(transition.predictions["graph"], k, universe, fill_scores=transition.predictions["graph"].get("per_test_scores", {}))


def router_selection(transition: Transition, k: int) -> list[str]:
    universe, scores = component_score_maps(transition)
    channels = routed_components(transition.route)
    router_scores = {
        test_id: max(scores[channel].get(test_id, 0.0) for channel in channels)
        for test_id in universe
    }
    return complete_selection(sort_by_score(router_scores, universe), k, universe)


def action_selection(transition: Transition, k: int, action: str) -> list[str]:
    universe, scores = component_score_maps(transition)
    base = base_selection(transition, k)
    base_candidates = set(transition.predictions["agent"].get("candidate_test_ids", []))
    target = min(k, len(universe))
    quota = int(math.ceil(0.20 * target))

    if action == "no_change":
        return base

    if action == "critic_restraint":
        no_critic = transition.predictions["no_critic"]
        return top_k_from_prediction(no_critic, k, universe, fill_scores=no_critic.get("per_test_scores", {}))

    if action == "use_graph":
        return graph_selection(transition, k)

    if action == "admission_expansion":
        outside = [test_id for test_id in universe if test_id not in base_candidates]
        outside_score = {
            test_id: max(scores[channel].get(test_id, 0.0) for channel in COMPONENTS)
            for test_id in outside
        }
        added = sort_by_score(outside_score, outside)[:quota]
        # Backfilled baseline IDs can already be outside the candidate pool.
        # Exclude reserves before retaining the baseline prefix, then refill
        # deterministically after deduplication to enforce matched cardinality.
        reserved = set(added)
        retained = [test_id for test_id in base if test_id not in reserved][: target - len(added)]
        return complete_selection([*retained, *added], k, universe, fallback=base)

    if action.startswith("preserve_"):
        signal = action.removeprefix("preserve_")
        if signal not in COMPONENTS:
            raise ValueError(f"Unknown signal-preservation action: {action}")
        eligible = [test_id for test_id in universe if test_id in base_candidates]
        reserved = sort_by_score(scores[signal], eligible)[:quota]
        return complete_selection([*reserved, *base], k, universe)

    raise ValueError(f"Unknown action: {action}")


def validate_selection(transition: Transition, k: int, selected: Sequence[str], *, label: str) -> None:
    universe, _ = component_score_maps(transition)
    target = min(k, len(universe))
    if len(selected) != target or len(set(selected)) != target or not set(selected).issubset(universe):
        raise ValueError(
            f"{transition.domain}/cycle_{transition.cycle}, K={k}, {label}: "
            f"expected {target} distinct valid IDs, got {list(selected)!r}"
        )


def validate_action_portfolio(transition: Transition, k: int) -> dict[str, tuple[str, ...]]:
    """Validate every intervention, including ones no policy ultimately uses."""
    selections = {}
    for action in ACTION_ORDER:
        selected = tuple(action_selection(transition, k, action))
        validate_selection(transition, k, selected, label=action)
        selections[action] = selected
    return selections


def evaluate(selected: Sequence[str], impacted: frozenset[str]) -> dict[str, float | int]:
    selected_set = set(selected)
    tp = len(selected_set & impacted)
    fp = len(selected_set - impacted)
    fn = len(impacted - selected_set)
    precision = tp / len(selected_set) if selected_set else 0.0
    recall = tp / len(impacted) if impacted else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "selected_count": len(selected_set),
        "impacted_count": len(impacted),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def delta_vs_base(action_ids: Sequence[str], base_ids: Sequence[str], impacted: frozenset[str]) -> dict[str, int]:
    action_set, base_set = set(action_ids), set(base_ids)
    recovered = len((action_set - base_set) & impacted)
    lost = len((base_set - action_set) & impacted)
    added_fp = len((action_set - base_set) - impacted)
    removed_fp = len((base_set - action_set) - impacted)
    return {
        "recovered_tp": recovered,
        "lost_tp": lost,
        "net_tp": recovered - lost,
        "added_fp": added_fp,
        "removed_fp": removed_fp,
    }


def failure_diagnosis(transition: Transition, k: int) -> dict[str, Any]:
    impacted = transition.impacted
    base = set(base_selection(transition, k))
    candidates = set(transition.predictions["agent"].get("candidate_test_ids", []))
    no_critic = set(action_selection(transition, k, "critic_restraint"))
    missed = impacted - base

    stage = Counter()
    signal_recovery = Counter()
    for test_id in missed:
        if test_id not in candidates:
            stage["not_admitted"] += 1
        elif test_id in no_critic:
            stage["critic_harm"] += 1
        else:
            stage["eligible_below_cutoff"] += 1

    universe, scores = component_score_maps(transition)
    for signal in COMPONENTS:
        signal_top = set(sort_by_score(scores[signal], universe)[: min(k, len(universe))])
        signal_recovery[signal] = len(missed & signal_top)

    return {
        "missed_count": len(missed),
        "stage_counts": {name: stage[name] for name in STAGE_ORDER if stage[name] > 0},
        "signal_recovery": dict(signal_recovery),
    }


def action_delta(transition: Transition, k: int, action: str) -> dict[str, int]:
    base = base_selection(transition, k)
    selected = action_selection(transition, k, action)
    return delta_vs_base(selected, base, transition.impacted)


def ordered_counts(counts: Mapping[str, int], order: Sequence[str]) -> list[str]:
    """Return positive-count entries by descending count and fixed tie order."""
    return sorted((name for name in order if counts.get(name, 0) > 0), key=lambda name: (-counts[name], order.index(name)))


def stage_summary(history: Sequence[Transition], k: int) -> tuple[Counter, Counter, dict[tuple[str, int], str]]:
    stages: Counter = Counter()
    signals: Counter = Counter()
    dominant_by_transition = {}
    for transition in history:
        diagnosis = failure_diagnosis(transition, k)
        stages.update(diagnosis["stage_counts"])
        signals.update(diagnosis["signal_recovery"])
        ranked = ordered_counts(diagnosis["stage_counts"], STAGE_ORDER)
        if ranked:
            # Cycle numbers repeat across domains; cycle alone loses evidence.
            dominant_by_transition[(transition.domain, transition.cycle)] = ranked[0]
    return stages, signals, dominant_by_transition


def stage_action_family(dominant_stage: str, signals: Mapping[str, int]) -> list[str]:
    if dominant_stage == "not_admitted":
        interventions = ["admission_expansion", "use_graph"]
    elif dominant_stage == "critic_harm":
        interventions = ["critic_restraint", "use_graph"]
    else:
        top_signals = ordered_counts(signals, SIGNAL_ORDER)[:2]
        interventions = [f"preserve_{signal}" for signal in top_signals] + ["use_graph"]
    return ["no_change", *interventions]


def choose_replay(history: Sequence[Transition], current: Transition, k: int, *, match_route: bool, use_stage: bool) -> ReplayDecision:
    """Factorial ablation: only route matching and stage filtering vary.

    Every arm uses ACTION_ORDER as its underlying portfolio, strictly positive
    historical net TP before intervention, the same replay utility, and the
    same canonical action tie rule. Stage filtering restricts the action family
    and retains history whose dominant failure stage matches the pooled stage.
    Neither the current labels nor current diagnosis are read.
    """
    matched = [transition for transition in history if transition.route == current.route] if match_route else []
    evidence = matched or list(history)
    relevant = evidence
    candidates = list(ACTION_ORDER)
    stages: Counter = Counter()
    signals: Counter = Counter()
    dominant_stage = None
    if use_stage:
        stages, signals, dominant_by_transition = stage_summary(evidence, k)
        ranked = ordered_counts(stages, STAGE_ORDER)
        if ranked:
            dominant_stage = ranked[0]
            family = set(stage_action_family(dominant_stage, signals))
            candidates = [action for action in ACTION_ORDER if action in family]
            relevant = [transition for transition in evidence if dominant_by_transition.get((transition.domain, transition.cycle)) == dominant_stage] or evidence
        else:
            candidates = ["no_change"]

    scored: list[tuple[int, int, int, str]] = []
    utilities = {}
    for action in candidates:
        totals: Counter = Counter()
        for transition in relevant:
            totals.update(action_delta(transition, k, action))
        admitted = action == "no_change" or totals["net_tp"] > 0
        utilities[action] = {
            "net_tp": totals["net_tp"],
            "fp_reduction": totals["removed_fp"] - totals["added_fp"],
            "passes_positive_net_tp_rule": admitted,
        }
        if admitted:
            scored.append((totals["net_tp"], totals["removed_fp"] - totals["added_fp"], -ACTION_ORDER.index(action), action))
    action = max(scored)[-1] if scored else "no_change"
    return ReplayDecision(action, {
        "route_matching": match_route,
        "stage_filtering": use_stage,
        "route_fallback_used": bool(match_route and history and not matched),
        "history_keys": [[item.domain, item.cycle] for item in history],
        "evidence_keys": [[item.domain, item.cycle] for item in evidence],
        "relevant_history_keys": [[item.domain, item.cycle] for item in relevant],
        "stage_counts": dict(stages),
        "signal_recovery": dict(signals),
        "dominant_stage": dominant_stage,
        "candidate_actions": candidates,
        "utilities": utilities,
        "action": action,
    })


def choose_history_replay(history: Sequence[Transition], current: Transition, k: int) -> str:
    return choose_replay(history, current, k, match_route=False, use_stage=False).action


def choose_route_only_replay(history: Sequence[Transition], current: Transition, k: int) -> str:
    return choose_replay(history, current, k, match_route=True, use_stage=False).action


def choose_stage_only_replay(history: Sequence[Transition], current: Transition, k: int) -> str:
    return choose_replay(history, current, k, match_route=False, use_stage=True).action


def choose_route_stage_replay(history: Sequence[Transition], current: Transition, k: int) -> str:
    return choose_replay(history, current, k, match_route=True, use_stage=True).action


def choose_diagnosis_blind(history: Sequence[Transition], k: int) -> str:
    if not history:
        return "no_change"
    scored: list[tuple[int, int, int, str]] = []
    for order_index, action in enumerate(ACTION_ORDER):
        totals = Counter()
        for transition in history:
            totals.update(action_delta(transition, k, action))
        scored.append((totals["net_tp"], -totals["added_fp"], -order_index, action))
    return max(scored)[-1]


def choose_diagnosis_guided(history: Sequence[Transition], current: Transition, k: int) -> str:
    if not history:
        return "no_change"
    matched = [transition for transition in history if transition.route == current.route]
    evidence_history = matched or list(history)
    stages = Counter()
    signals = Counter()
    for transition in evidence_history:
        diagnosis = failure_diagnosis(transition, k)
        stages.update(diagnosis["stage_counts"])
        signals.update(diagnosis["signal_recovery"])

    if not stages or sum(stages.values()) == 0:
        return "no_change"
    dominant_stage = ordered_counts(stages, STAGE_ORDER)[0]
    dominant_count = stages[dominant_stage]
    total = sum(stages.values())
    if dominant_stage == "not_admitted" and dominant_count / total >= 0.25:
        return "admission_expansion"
    if dominant_stage == "critic_harm" and dominant_count / total >= 0.15:
        return "critic_restraint"
    if dominant_stage == "eligible_below_cutoff" and signals:
        ranked_signals = ordered_counts(signals, SIGNAL_ORDER)
        if not ranked_signals:
            return "no_change"
        signal = ranked_signals[0]
        count = signals[signal]
        if count > 0:
            return f"preserve_{signal}"
    return "no_change"


def choose_diagnosis_guided_validated(history: Sequence[Transition], current: Transition, k: int) -> str:
    """Choose an action only when prior intervention replays support it.

    The diagnosis narrows the action family; prior action outcomes determine
    whether an intervention is used. Current-transition outcomes are never
    inspected.
    """
    if not history:
        return "no_change"
    matched = [transition for transition in history if transition.route == current.route]
    evidence_history = matched or list(history)

    stage_counts, signal_counts, dominant_stage_by_transition = stage_summary(evidence_history, k)

    if not stage_counts:
        return "no_change"
    dominant_stage = ordered_counts(stage_counts, STAGE_ORDER)[0]
    candidate_actions = stage_action_family(dominant_stage, signal_counts)

    relevant = [
        transition for transition in evidence_history
        if dominant_stage_by_transition.get((transition.domain, transition.cycle)) == dominant_stage
    ] or evidence_history

    scored: list[tuple[int, int, int, str]] = []
    for order_index, action in enumerate(candidate_actions):
        totals = Counter()
        for transition in relevant:
            totals.update(action_delta(transition, k, action))
        # Require a positive net true-positive history before changing policy.
        if action != "no_change" and totals["net_tp"] <= 0:
            continue
        scored.append((totals["net_tp"], totals["removed_fp"] - totals["added_fp"], -order_index, action))
    return max(scored)[-1] if scored else "no_change"


def choose_oracle_action(transition: Transition, k: int) -> str:
    base = base_selection(transition, k)
    scored: list[tuple[int, int, int, str]] = []
    for order_index, action in enumerate(ACTION_ORDER):
        selected = action_selection(transition, k, action)
        delta = delta_vs_base(selected, base, transition.impacted)
        scored.append((delta["net_tp"], -delta["added_fp"], -order_index, action))
    return max(scored)[-1]


def random_selection(transition: Transition, k: int, seed: int) -> list[str]:
    universe, _ = component_score_maps(transition)
    rng = random.Random(seed)
    return rng.sample(universe, k=min(k, len(universe)))


def random_seed(domain: str, cycle: int, budget: int, repetition: int) -> int:
    """Stable across Python processes, unlike Python's salted hash(domain)."""
    key = json.dumps([domain, cycle, budget, repetition], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def load_transitions(results_root: Path) -> dict[str, list[Transition]]:
    domains: dict[str, list[Transition]] = {}
    for domain_dir in sorted(path for path in results_root.iterdir() if path.is_dir()):
        transitions: list[Transition] = []
        for cycle_dir in sorted(domain_dir.glob("cycle_*")):
            prediction_dir = cycle_dir / "predictions"
            gt_path = cycle_dir / "ground_truth_impacted_tests.json"
            if not prediction_dir.is_dir() or not gt_path.exists():
                continue
            predictions: dict[str, Mapping[str, Any]] = {}
            missing = []
            for name, filename in PREDICTION_FILES.items():
                path = prediction_dir / filename
                if path.exists():
                    predictions[name] = load_json(path)
                else:
                    missing.append(filename)
            if missing:
                raise FileNotFoundError(f"{cycle_dir}: missing predictions {missing}")
            gt = load_json(gt_path)
            changed = tuple(str(value) for value in gt.get("changed_document_ids", []))
            impacted = frozenset(str(value) for value in gt.get("impacted_test_ids", []))
            cycle = int(gt.get("cycle_index", cycle_dir.name.split("_")[-1]))
            transitions.append(
                Transition(
                    domain=domain_dir.name,
                    cycle=cycle,
                    changed_ids=changed,
                    route=classify_route(domain_dir.name, changed),
                    impacted=impacted,
                    predictions=predictions,
                )
            )
        if transitions:
            domains[domain_dir.name] = sorted(transitions, key=lambda item: item.cycle)
    if not domains:
        raise RuntimeError(f"No complete transitions found under {results_root}")
    return domains


def t_interval(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    # Small-sample 95% t critical values, df 1..30; fallback 1.96.
    critical = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }.get(len(values) - 1, 1.96)
    margin = critical * stdev(values) / math.sqrt(len(values))
    center = mean(values)
    return (center - margin, center + margin)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def selection_membership(selected: Sequence[str], base: Sequence[str], impacted: frozenset[str]) -> dict[str, str]:
    selected_set, base_set = set(selected), set(base)
    return {
        "selected_ids_json": json.dumps(list(selected)),
        "recovered_ids_json": json.dumps(sorted((selected_set - base_set) & impacted)),
        "lost_ids_json": json.dumps(sorted((base_set - selected_set) & impacted)),
    }


def run(results_root: Path, output_dir: Path, budgets: Sequence[int], random_repetitions: int) -> None:
    if not budgets or any(budget < 0 for budget in budgets):
        raise ValueError("At least one nonnegative budget is required")
    if len(set(budgets)) != len(budgets):
        raise ValueError("Budgets must be distinct")
    if random_repetitions < 0:
        raise ValueError("Random repetitions must be nonnegative")
    domains = load_transitions(results_root)
    rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    diagnosis_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    replay_audit: list[dict[str, Any]] = []

    all_transitions = sorted(
        [transition for transitions in domains.values() for transition in transitions],
        key=lambda item: (item.cycle, item.domain),
    )

    keys = [(item.domain, item.cycle) for item in all_transitions]
    if len(set(keys)) != len(keys):
        raise ValueError("Transition (domain, cycle) identities must be unique")
    # Validate all nine alternatives for every transition/budget before any
    # historical replay or offline oracle can compare their outcomes.
    portfolios = {
        (budget, transition.domain, transition.cycle): validate_action_portfolio(transition, budget)
        for budget in budgets for transition in all_transitions
    }
    factorial_methods = {
        "history_replay": (False, False),
        "route_only_replay": (True, False),
        "stage_only_replay": (False, True),
        "route_stage_replay": (True, True),
    }

    for budget in budgets:
        for transition in all_transitions:
            domain = transition.domain
            history = [item for item in all_transitions if item.cycle < transition.cycle]
            delayed_history = [item for item in all_transitions if item.cycle < transition.cycle - 1]
            base = base_selection(transition, budget)
            portfolio = portfolios[(budget, domain, transition.cycle)]
            guided_action = choose_diagnosis_guided(history, transition, budget)
            blind_action = choose_diagnosis_blind(history, budget)
            delayed_action = choose_diagnosis_guided(delayed_history, transition, budget)
            validated_action = choose_diagnosis_guided_validated(history, transition, budget)
            validated_delayed_action = choose_diagnosis_guided_validated(delayed_history, transition, budget)
            oracle_action = choose_oracle_action(transition, budget)
            replay_decisions = {
                method: choose_replay(history, transition, budget, match_route=match_route, use_stage=use_stage)
                for method, (match_route, use_stage) in factorial_methods.items()
            }

            method_selections: dict[str, SelectionResult] = {
                "agent_backfill": SelectionResult(tuple(base), "no_change"),
                "legacy_graph": SelectionResult(tuple(graph_selection(transition, budget)), "legacy_graph"),
                "artifact_router": SelectionResult(tuple(router_selection(transition, budget)), transition.route),
                "diagnosis_blind": SelectionResult(tuple(action_selection(transition, budget, blind_action)), blind_action),
                "diagnosis_guided": SelectionResult(tuple(action_selection(transition, budget, guided_action)), guided_action),
                "diagnosis_guided_delay1": SelectionResult(tuple(action_selection(transition, budget, delayed_action)), delayed_action),
                "diagnosis_guided_validated": SelectionResult(tuple(action_selection(transition, budget, validated_action)), validated_action),
                "diagnosis_guided_validated_delay1": SelectionResult(tuple(action_selection(transition, budget, validated_delayed_action)), validated_delayed_action),
                "oracle_best_action": SelectionResult(tuple(action_selection(transition, budget, oracle_action)), oracle_action),
            }
            for method, decision in replay_decisions.items():
                method_selections[method] = SelectionResult(portfolio[decision.action], decision.action)
                replay_audit.append({
                    "domain": domain, "cycle": transition.cycle, "budget": budget,
                    "method": method, "current_route": transition.route,
                    **decision.audit,
                })

            for action, selected in portfolio.items():
                candidate_rows.append({
                    "domain": domain, "cycle": transition.cycle, "budget": budget,
                    "action": action,
                    **evaluate(selected, transition.impacted),
                    **delta_vs_base(selected, base, transition.impacted),
                    **selection_membership(selected, base, transition.impacted),
                })

            for method, result in method_selections.items():
                validate_selection(transition, budget, result.ids, label=method)
                metrics = evaluate(result.ids, transition.impacted)
                delta = delta_vs_base(result.ids, base, transition.impacted)
                rows.append(
                    {
                        "domain": domain,
                        "cycle": transition.cycle,
                        "route": transition.route,
                        "budget": budget,
                        "method": method,
                        "action": result.action,
                        "effective_seed": "",
                        **metrics,
                        **delta,
                        **selection_membership(result.ids, base, transition.impacted),
                    }
                )

            for repetition in range(random_repetitions):
                seed = random_seed(domain, transition.cycle, budget, repetition)
                selected = random_selection(transition, budget, seed=seed)
                validate_selection(transition, budget, selected, label=f"uniform_random/{repetition}")
                metrics = evaluate(selected, transition.impacted)
                delta = delta_vs_base(selected, base, transition.impacted)
                rows.append(
                    {
                        "domain": domain,
                        "cycle": transition.cycle,
                        "route": transition.route,
                        "budget": budget,
                        "method": "uniform_random",
                        "action": f"seed_{repetition}",
                        "effective_seed": seed,
                        **metrics,
                        **delta,
                        **selection_membership(selected, base, transition.impacted),
                    }
                )

            diagnosis = failure_diagnosis(transition, budget)
            diagnosis_rows.append(
                {
                    "domain": domain,
                    "cycle": transition.cycle,
                    "route": transition.route,
                    "budget": budget,
                    "missed_count": diagnosis["missed_count"],
                    "dominant_stage": next(iter(ordered_counts(diagnosis["stage_counts"], STAGE_ORDER)), "none"),
                    **{f"stage_{key}": value for key, value in diagnosis["stage_counts"].items()},
                    **{f"signal_{key}": value for key, value in diagnosis["signal_recovery"].items()},
                }
            )
            action_rows.append(
                {
                    "domain": domain,
                    "cycle": transition.cycle,
                    "route": transition.route,
                    "budget": budget,
                    "blind_action": blind_action,
                    "guided_action": guided_action,
                    "guided_delay1_action": delayed_action,
                    "validated_action": validated_action,
                    "validated_delay1_action": validated_delayed_action,
                    "oracle_action": oracle_action,
                    **{f"{method}_action": decision.action for method, decision in replay_decisions.items()},
                    "history_dominant_stage": replay_decisions["stage_only_replay"].audit["dominant_stage"],
                    "route_history_dominant_stage": replay_decisions["route_stage_replay"].audit["dominant_stage"],
                    "history_size": len(history),
                    "delayed_history_size": len(delayed_history),
                }
            )

    write_csv(output_dir / "per_transition_results.csv", rows)
    write_csv(output_dir / "policy_actions.csv", action_rows)
    write_csv(output_dir / "failure_stage_diagnostics.csv", diagnosis_rows)
    write_csv(output_dir / "candidate_action_results.csv", candidate_rows)
    (output_dir / "policy_replay_audit.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in replay_audit), encoding="utf-8"
    )

    # Aggregate repeated random seeds first, then transition-level method rows.
    grouped: dict[tuple[str, int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["domain"], int(row["cycle"]), int(row["budget"]), row["method"])].append(row)
    transition_rows: list[dict[str, Any]] = []
    metric_names = ["selected_count", "impacted_count", "tp", "fp", "fn", "precision", "recall", "f1", "recovered_tp", "lost_tp", "net_tp", "added_fp", "removed_fp"]
    for key, group in grouped.items():
        domain, cycle, budget, method = key
        transition_rows.append(
            {
                "domain": domain,
                "cycle": cycle,
                "budget": budget,
                "method": method,
                **{name: mean(float(row[name]) for row in group) for name in metric_names},
            }
        )
    write_csv(output_dir / "transition_level_results.csv", transition_rows)

    aggregate: list[dict[str, Any]] = []
    agg_groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in transition_rows:
        agg_groups[(row["domain"], int(row["budget"]), row["method"])].append(row)
    for key, group in sorted(agg_groups.items()):
        domain, budget, method = key
        item: dict[str, Any] = {
            "domain": domain,
            "budget": budget,
            "method": method,
            "transitions": len(group),
        }
        for metric in ["selected_count", "tp", "fp", "precision", "recall", "f1", "net_tp", "added_fp"]:
            values = [float(row[metric]) for row in group]
            lo, hi = t_interval(values)
            item[f"mean_{metric}"] = mean(values)
            item[f"ci95_low_{metric}"] = lo
            item[f"ci95_high_{metric}"] = hi
        aggregate.append(item)
    write_csv(output_dir / "aggregate_results.csv", aggregate)

    # Overall paired deltas across domains/transitions.
    overall: list[dict[str, Any]] = []
    overall_groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in transition_rows:
        overall_groups[(int(row["budget"]), row["method"])].append(row)
    for key, group in sorted(overall_groups.items()):
        budget, method = key
        delta_values = [float(row["net_tp"]) for row in group]
        recall_values = [float(row["recall"]) for row in group]
        f1_values = [float(row["f1"]) for row in group]
        d_lo, d_hi = t_interval(delta_values)
        r_lo, r_hi = t_interval(recall_values)
        f_lo, f_hi = t_interval(f1_values)
        overall.append(
            {
                "budget": budget,
                "method": method,
                "transitions": len(group),
                "mean_net_tp_vs_agent_backfill": mean(delta_values),
                "ci95_low_net_tp": d_lo,
                "ci95_high_net_tp": d_hi,
                "mean_recall": mean(recall_values),
                "ci95_low_recall": r_lo,
                "ci95_high_recall": r_hi,
                "mean_f1": mean(f1_values),
                "ci95_low_f1": f_lo,
                "ci95_high_f1": f_hi,
            }
        )
    write_csv(output_dir / "overall_results.csv", overall)

    manifest = {
        "source_results": str(results_root.resolve()),
        "domains": {domain: len(transitions) for domain, transitions in domains.items()},
        "budgets": list(budgets),
        "random_repetitions": random_repetitions,
        "outcome": "legacy behavioral-impact proxy label",
        "interpretation": "controlled surrogate pilot; not human-confirmed regression evaluation",
        "selection_count_matching": True,
        "candidate_selections_validated": len(portfolios) * len(ACTION_ORDER),
        "selection_target": "min(K, number of IDs in agent per_test_scores)",
        "action_order": ACTION_ORDER,
        "stage_tie_order": STAGE_ORDER,
        "signal_tie_order": SIGNAL_ORDER,
        "factorial_controls": {
            method: {"route_matching": route, "stage_filtering": stage}
            for method, (route, stage) in factorial_methods.items()
        },
        "factorial_utility": "sum(net_tp), then sum(removed_fp - added_fp), then ACTION_ORDER; interventions require positive sum(net_tp)",
        "factorial_stage_filter": "diagnosed action family and history matching pooled dominant stage; preserve top two historically recovering signals",
        "factorial_route_fallback": "use all strictly earlier cycles when the route has no historical match",
        "random_seed_scheme": "first 8 SHA-256 bytes of compact JSON [domain, cycle, budget, repetition], interpreted big-endian; recorded per row",
        "policy_information_boundary": "prior transitions only; oracle_best_action is offline upper bound",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budgets", default="15,30,45")
    parser.add_argument("--random-repetitions", type=int, default=50)
    args = parser.parse_args()
    budgets = [int(value.strip()) for value in args.budgets.split(",") if value.strip()]
    run(args.results_root, args.output_dir, budgets, args.random_repetitions)
