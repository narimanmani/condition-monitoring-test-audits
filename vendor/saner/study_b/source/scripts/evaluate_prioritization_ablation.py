from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pvariance
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from _common import ROOT
from app.config import TraceSelectConfig
from app.types import TestCase
from app.utils import read_text_files
from trace_select.ai_agent_impact_benchmark import (
    AIAgentImpactBenchmark,
    AgentRuntimeArtifact,
    BenchmarkCycleSelection,
    GroundTruthConfig,
    load_tests,
)
from trace_select.cdm.drift_monitor import DriftMonitor
from trace_select.evaluation_metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k
from trace_select.impact_agents import ImpactAgentContext


@dataclass
class EvalRow:
    predictor: str
    cycle_index: int
    k: int
    top_n: int
    distractors: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg: float
    f1_at_k: float
    failing_coverage_ratio: float
    all_failing_included: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predictor": self.predictor,
            "cycle_index": self.cycle_index,
            "k": self.k,
            "top_n": self.top_n,
            "distractors": self.distractors,
            "precision_at_k": round(self.precision_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "mrr": round(self.mrr, 6),
            "ndcg": round(self.ndcg, 6),
            "f1_at_k": round(self.f1_at_k, 6),
            "failing_coverage_ratio": round(self.failing_coverage_ratio, 6),
            "all_failing_included": self.all_failing_included,
        }


def _fit_schedule(values: Sequence[str], cycles: int) -> List[str]:
    if not values:
        return []
    if len(values) >= cycles:
        return list(values[:cycles])
    return [*values, *([values[-1]] * (cycles - len(values)))]


def _parse_csv_arg(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _predictor_pool(benchmark: AIAgentImpactBenchmark, include_ablations: bool) -> Sequence[Any]:
    if not include_ablations:
        return benchmark.predictors
    return [*benchmark.predictors, *benchmark.ablation_predictors]


def _ranked_ids(artifact: AgentRuntimeArtifact) -> List[str]:
    if artifact.ranked_test_ids:
        return list(artifact.ranked_test_ids)
    return [test_id for test_id, _ in sorted(artifact.per_test_scores.items(), key=lambda item: item[1], reverse=True)]


def _global_candidate_pool(
    artifacts: Mapping[str, AgentRuntimeArtifact],
    tests: Sequence[TestCase],
    top_n: int,
    distractors: int,
    seed: int,
) -> Set[str]:
    combined: Dict[str, float] = {}
    for artifact in artifacts.values():
        for test_id, score in artifact.per_test_scores.items():
            combined[test_id] = max(combined.get(test_id, float("-inf")), float(score))
    if not combined:
        combined = {test.test_id: 0.0 for test in tests}
    ranked = [test_id for test_id, _ in sorted(combined.items(), key=lambda item: (item[1], item[0]), reverse=True)]
    pool = set(ranked[:top_n])
    if distractors > 0:
        rng = random.Random(seed)
        outside = [test.test_id for test in tests if test.test_id not in pool]
        rng.shuffle(outside)
        pool.update(outside[:distractors])
    return pool


def _safe_f1(p: float, r: float) -> float:
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def _stratify_truth(truth: Set[str], tests_by_id: Mapping[str, TestCase], group_by: str) -> Dict[str, Set[str]]:
    groups: Dict[str, Set[str]] = {}
    for test_id in truth:
        test = tests_by_id.get(test_id)
        if not test:
            continue
        if group_by == "cluster":
            key = str(test.metadata.get("variant_type") or test.metadata.get("topic") or "unknown")
        else:
            key = str(test.intent or "unknown")
        groups.setdefault(key, set()).add(test_id)
    return groups


def _run_analysis(args: argparse.Namespace) -> Tuple[List[EvalRow], List[Dict[str, Any]], List[Dict[str, Any]]]:
    tests = load_tests(Path(args.test_catalog))
    tests_by_id = {test.test_id: test for test in tests}
    benchmark = AIAgentImpactBenchmark(
        config=TraceSelectConfig(seed=args.seed, oracle_samples_k=1),
        ground_truth_config=GroundTruthConfig(replicates=args.replicates),
        backend=args.backend,
        model_version=args.model_version,
        seed=args.seed,
        budget_k=max(args.k_values),
    )

    corpus_schedule = _fit_schedule(_parse_csv_arg(args.corpus_schedule), args.cycles)
    index_schedule = _fit_schedule(_parse_csv_arg(args.index_schedule), args.cycles)
    selections = [
        BenchmarkCycleSelection(
            cycle_index=i + 1,
            corpus_path=(ROOT / corpus_schedule[i]).resolve() if not Path(corpus_schedule[i]).is_absolute() else Path(corpus_schedule[i]),
            index_version=index_schedule[i],
        )
        for i in range(args.cycles)
    ]

    snapshots: Dict[int, Any] = {}
    fingerprints: Dict[int, Any] = {}
    monitor = DriftMonitor(benchmark.config)
    for selection in selections:
        snapshots[selection.cycle_index] = benchmark._run_cycle_snapshot(tests, selection)
        fingerprints[selection.cycle_index] = benchmark._fingerprints(selection)

    rows: List[EvalRow] = []
    diagnostics: List[Dict[str, Any]] = []
    stratified: List[Dict[str, Any]] = []
    predictors = _predictor_pool(benchmark, args.include_ablations)

    for selection in selections[1:]:
        previous = snapshots[selection.cycle_index - 1]
        current = snapshots[selection.cycle_index]
        all_events = monitor.compare_all(fingerprints[selection.cycle_index - 1], fingerprints[selection.cycle_index])
        detected_events = [event for event in all_events if event.drift_score >= benchmark.config.drift_tau_delta]
        changed_docs = benchmark._changed_document_ids(detected_events)
        truth, _ = benchmark._ground_truth(previous, current)

        context = ImpactAgentContext(
            tests=tests,
            drift_events=detected_events,
            changed_document_ids=set(changed_docs),
            previous_docs=read_text_files(Path(previous.corpus_path)),
            current_docs=read_text_files(Path(current.corpus_path)),
            cycle_index=selection.cycle_index,
            budget_k=max(args.k_values),
        )

        artifacts: Dict[str, AgentRuntimeArtifact] = {}
        for predictor in predictors:
            if hasattr(predictor, "budget_k"):
                predictor.budget_k = max(args.k_values)
            if hasattr(predictor, "predictor") and hasattr(getattr(predictor, "predictor"), "budget_k"):
                predictor.predictor.budget_k = max(args.k_values)
            artifact = predictor.predict(context)
            artifacts[artifact.predictor_name] = artifact

        for k in args.k_values:
            candidate_pool = _global_candidate_pool(
                artifacts,
                tests,
                args.top_n,
                args.random_distractors,
                seed=args.seed + selection.cycle_index * 100 + k,
            )
            selected_by_predictor: Dict[str, List[str]] = {}
            for name, artifact in artifacts.items():
                ranked = [test_id for test_id in _ranked_ids(artifact) if test_id in candidate_pool]
                topk = ranked[:k]
                selected_by_predictor[name] = topk
                p_at_k = precision_at_k(topk, truth, k)
                r_at_k = recall_at_k(topk, truth, k)
                rows.append(
                    EvalRow(
                        predictor=name,
                        cycle_index=selection.cycle_index,
                        k=k,
                        top_n=args.top_n,
                        distractors=args.random_distractors,
                        precision_at_k=p_at_k,
                        recall_at_k=r_at_k,
                        mrr=mean_reciprocal_rank(topk, truth, k),
                        ndcg=ndcg_at_k(topk, truth, k),
                        f1_at_k=_safe_f1(p_at_k, r_at_k),
                        failing_coverage_ratio=r_at_k,
                        all_failing_included=1 if truth and set(truth).issubset(set(topk)) else 0,
                    )
                )

                group_truth = _stratify_truth(truth, tests_by_id, args.group_by)
                group_recalls = []
                for group, group_ids in group_truth.items():
                    recall_group = recall_at_k(topk, group_ids, k)
                    group_recalls.append(recall_group)
                    stratified.append(
                        {
                            "cycle_index": selection.cycle_index,
                            "predictor": name,
                            "k": k,
                            "group": group,
                            "group_size": len(group_ids),
                            "recall_at_k": round(recall_group, 6),
                        }
                    )
                stratified.append(
                    {
                        "cycle_index": selection.cycle_index,
                        "predictor": name,
                        "k": k,
                        "group": "__variance__",
                        "group_size": len(group_truth),
                        "recall_at_k": round(pvariance(group_recalls), 6) if len(group_recalls) > 1 else 0.0,
                    }
                )

            names = sorted(selected_by_predictor)
            for i, left in enumerate(names):
                for right in names[i + 1 :]:
                    lset = set(selected_by_predictor[left])
                    rset = set(selected_by_predictor[right])
                    union = lset | rset
                    overlap = len(lset & rset) / len(union) if union else 1.0
                    diagnostics.append(
                        {
                            "cycle_index": selection.cycle_index,
                            "k": k,
                            "left": left,
                            "right": right,
                            "jaccard_overlap": round(overlap, 6),
                        }
                    )

    return rows, diagnostics, stratified


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows_list = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows_list:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_list[0].keys()))
        writer.writeheader()
        writer.writerows(rows_list)


def _aggregate(rows: Sequence[EvalRow]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, int], List[EvalRow]] = {}
    for row in rows:
        grouped.setdefault((row.predictor, row.k), []).append(row)
    output: List[Dict[str, Any]] = []
    for (predictor, k), items in sorted(grouped.items()):
        output.append(
            {
                "predictor": predictor,
                "k": k,
                "macro_precision_at_k": round(mean(item.precision_at_k for item in items), 6),
                "macro_recall_at_k": round(mean(item.recall_at_k for item in items), 6),
                "macro_f1_at_k": round(mean(item.f1_at_k for item in items), 6),
                "macro_mrr": round(mean(item.mrr for item in items), 6),
                "macro_ndcg": round(mean(item.ndcg for item in items), 6),
                "macro_failing_coverage_ratio": round(mean(item.failing_coverage_ratio for item in items), 6),
                "all_failings_always_selected_rate": round(mean(item.all_failing_included for item in items), 6),
                "cycles": len(items),
            }
        )
    return output


def _make_rank_diff_rows(rows: Sequence[EvalRow]) -> List[Dict[str, Any]]:
    per_key: Dict[Tuple[int, int], Dict[str, EvalRow]] = {}
    for row in rows:
        per_key.setdefault((row.cycle_index, row.k), {})[row.predictor] = row
    out: List[Dict[str, Any]] = []
    for (cycle, k), row_map in sorted(per_key.items()):
        for a_name, a_row in sorted(row_map.items()):
            for b_name, b_row in sorted(row_map.items()):
                if a_name >= b_name:
                    continue
                if abs(a_row.f1_at_k - b_row.f1_at_k) < 1e-12 and (
                    abs(a_row.mrr - b_row.mrr) > 1e-12 or abs(a_row.ndcg - b_row.ndcg) > 1e-12
                ):
                    out.append(
                        {
                            "cycle_index": cycle,
                            "k": k,
                            "left": a_name,
                            "right": b_name,
                            "f1_at_k": round(a_row.f1_at_k, 6),
                            "left_mrr": round(a_row.mrr, 6),
                            "right_mrr": round(b_row.mrr, 6),
                            "left_ndcg": round(a_row.ndcg, 6),
                            "right_ndcg": round(b_row.ndcg, 6),
                        }
                    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Ranking-sensitive evaluation for prioritization predictors.")
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--corpus-schedule", default="data/corpus_v1,data/corpus_v2,data/corpus_v3")
    parser.add_argument("--index-schedule", default="index_v1,index_v2,index_v3")
    parser.add_argument("--test-catalog", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id", default="prioritization_eval_debug")
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 8, 10])
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--random-distractors", type=int, default=0)
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--group-by", choices=["intent", "cluster"], default="cluster")
    args = parser.parse_args()

    rows, diagnostics, stratified = _run_analysis(args)
    aggregate = _aggregate(rows)
    rank_diffs = _make_rank_diff_rows(rows)

    run_root = args.output_dir / args.run_id
    run_root.mkdir(parents=True, exist_ok=True)
    _write_csv(run_root / "per_cycle_predictor_metrics.csv", [row.to_dict() for row in rows])
    _write_csv(run_root / "predictor_comparison_table.csv", aggregate)
    _write_csv(run_root / "selection_overlap_diagnostics.csv", diagnostics)
    _write_csv(run_root / "stratified_group_metrics.csv", stratified)
    _write_csv(run_root / "rank_difference_same_f1.csv", rank_diffs)
    (run_root / "summary_table.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    print(f"[OK] Wrote evaluation outputs to {run_root}")
    for row in aggregate:
        print(row)


if __name__ == "__main__":
    main()


