from __future__ import annotations

from typing import List

from trace_select.models import Budget, ExecutionCandidate, ExecutionPlan, ScheduledTest
from trace_select.ras.cost_model import CostModel


class ExecutionPlanner:
    """Heuristic budget-aware scheduler replaceable by a Pareto optimizer later."""

    def __init__(self) -> None:
        self.cost_model = CostModel()

    def choose_mode(self, item: ExecutionCandidate, remaining: Budget) -> str | None:
        preferred_modes = sorted(
            item.candidate_modes,
            key=lambda mode: {
                "cached": 0,
                "cpu": 1,
                "gpu": 2,
                "full-fidelity": 3,
            }.get(mode, 99),
        )
        if item.priority_score > 0.9 or item.risk_features.severity >= 5:
            preferred_modes = list(reversed(preferred_modes))
        for mode in preferred_modes:
            runtime_ms, energy_wh, cost_usd = self.cost_model.estimate(mode)
            if runtime_ms <= remaining.max_runtime_ms and energy_wh <= remaining.max_energy_wh and cost_usd <= remaining.max_cost_usd:
                return mode
        return None

    def build_plan(self, prioritized_tests: List[ExecutionCandidate], budget: Budget) -> ExecutionPlan:
        remaining_runtime = budget.max_runtime_ms
        remaining_energy = budget.max_energy_wh
        remaining_cost = budget.max_cost_usd
        scheduled_tests: List[ScheduledTest] = []
        skipped_candidates: List[str] = []

        for rank, item in enumerate(prioritized_tests, start=1):
            mode = self.choose_mode(
                item,
                Budget(
                    max_energy_wh=remaining_energy,
                    max_runtime_ms=remaining_runtime,
                    max_cost_usd=remaining_cost,
                ),
            )
            if mode is None:
                skipped_candidates.append(item.test_case.test_id)
                continue
            runtime_ms, energy_wh, cost_usd = self.cost_model.estimate(mode)
            scheduled_tests.append(
                ScheduledTest(
                    test_case=item.test_case,
                    selected_mode=mode,
                    planned_runtime_ms=runtime_ms,
                    planned_energy_wh=energy_wh,
                    planned_cost_usd=cost_usd,
                    priority_score=item.priority_score,
                    behavior_node_id=item.behavior_node_id,
                    selection_reason={
                        "rank": rank,
                        "priority_score": item.priority_score,
                        "candidate_modes": item.candidate_modes,
                        "activation_reasons": item.activation_reasons,
                        "feature_breakdown": item.feature_breakdown,
                    },
                )
            )
            remaining_runtime -= runtime_ms
            remaining_energy -= energy_wh
            remaining_cost -= cost_usd

        total_runtime = sum(item.planned_runtime_ms for item in scheduled_tests)
        total_energy = sum(item.planned_energy_wh for item in scheduled_tests)
        total_cost = sum(item.planned_cost_usd for item in scheduled_tests)
        return ExecutionPlan(
            scheduled_tests=scheduled_tests,
            budget=budget,
            total_runtime_ms=total_runtime,
            total_energy_wh=total_energy,
            total_cost_usd=total_cost,
            skipped_candidates=skipped_candidates,
            metadata={
                "budget_remaining": {
                    "runtime_ms": remaining_runtime,
                    "energy_wh": remaining_energy,
                    "cost_usd": remaining_cost,
                }
            },
        )


