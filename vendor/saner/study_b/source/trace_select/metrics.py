from __future__ import annotations

from typing import Dict, List

from app.types import CoverageSnapshot, OracleVerdict, PipelineResult, TestCase


def summarize_execution(
    tests: List[TestCase],
    results: Dict[str, PipelineResult],
    verdicts: Dict[str, OracleVerdict],
    baseline_passes: Dict[str, bool],
    coverage: CoverageSnapshot,
) -> Dict[str, float]:
    total = max(len(results), 1)
    passes = sum(1 for verdict in verdicts.values() if verdict.passed)
    baseline_matches = sum(
        1 for test in tests
        if test.test_id in results and (verdicts[test.test_id].passed == baseline_passes.get(test.test_id, False))
    )
    critical_failures = sum(
        1 for test in tests
        if test.test_id in verdicts and not verdicts[test.test_id].passed and test.risk >= 4
    )
    total_latency = sum(result.latency_ms for result in results.values())
    total_energy = sum(result.energy_wh for result in results.values())
    total_cost = sum(result.cost_usd for result in results.values())

    ordered = sorted(results.values(), key=lambda item: item.extra.get("execution_order", 0))
    running_time = 0.0
    ttfcd = None
    failure_orders: List[int] = []
    for result in ordered:
        running_time += result.latency_ms
        verdict = verdicts[result.test_id]
        if not verdict.passed:
            failure_orders.append(int(result.extra.get("execution_order", 0)))
            corresponding = next((test for test in tests if test.test_id == result.test_id), None)
            if corresponding and corresponding.risk >= 4 and ttfcd is None:
                ttfcd = running_time

    return {
        "tests_executed": float(len(results)),
        "pass_rate": passes / total,
        "baseline_agreement": baseline_matches / total,
        "critical_failures": float(critical_failures),
        "ttfcd_ms": ttfcd if ttfcd is not None else total_latency,
        "runtime_ms": total_latency,
        "energy_wh": total_energy,
        "cost_usd": total_cost,
        "cv": coverage.cv,
        "ce": coverage.ce,
        "crisk": coverage.crisk,
        "failures_found": float(len(failure_orders)),
    }


