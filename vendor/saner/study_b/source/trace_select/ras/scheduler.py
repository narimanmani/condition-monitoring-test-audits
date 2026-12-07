from __future__ import annotations

from typing import List

from trace_select.models import Budget, ExecutionCandidate, ExecutionPlan
from trace_select.ras.planner import ExecutionPlanner


class ResourceAwareScheduler:
    def __init__(self) -> None:
        self.planner = ExecutionPlanner()

    def schedule(self, prioritized_tests: List[ExecutionCandidate], budget: Budget) -> ExecutionPlan:
        return self.planner.build_plan(prioritized_tests, budget)


