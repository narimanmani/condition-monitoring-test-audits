#!/usr/bin/env python3
"""Frozen synthetic mechanism trial using the existing TF-IDF SUT and selectors.

prepare creates inputs only; development evaluates no held-out cell; evaluate
requires a recorded protocol acknowledgement. This is a prequential initial
entity-holdout trial, not independent-project or natural-fault validation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKLOADS = ("nutrosal_rag", "microservice_app", "cicd_pipeline")
SUBJECTS = ("wellness guidance", "service support", "delivery operations")
ROUTES = ("document_corpus", "service_contract", "workflow_policy")
REGIMES = ("admission_limited", "critic_associated", "below_cutoff")
PANELS = (173, 947)
K = 9
WEIGHTS = {"structural": .14, "direct_document": .18, "semantic": .28, "retrieval": .28, "risk": .12}
ANCHORS = ("azalea birch cedar dahlia elm fir gardenia hazel iris jasmine kelp lavender maple nettle olive poplar quince rose sage thyme umber violet willow xylem yarrow zinnia acacia begonia clover dogwood elder fennel ginger hemlock indigo juniper").split()
SOURCE_FILES = ("app/simple_rag.py", "app/utils.py", "app/config.py", "app/telemetry.py", "app/citations.py", "trace_select/impact_agents.py", "trace_select/langgraph_runtime.py", "trace_select/cdm/impact_mapper.py", "trace_select/models.py")
METHODS = ("base", "development_component", "history_only", "route_only", "route_stage", "always_recovery")


def stable_seed(*parts):
    return int(hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()[:16], 16)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_runtime(source_root, policy_path):
    sys.path.insert(0, str(source_root))
    from app.config import TraceSelectConfig
    from app.simple_rag import SimpleRAGBackend
    from trace_select.impact_agents import AgentConsensusPredictor, ImpactAgentContext
    from trace_select.langgraph_runtime import LangGraphConsensusPredictor
    from trace_select.models import DriftEvent, TestCase
    spec = importlib.util.spec_from_file_location("controlled_shared_policy", policy_path)
    policy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = policy
    spec.loader.exec_module(policy)
    return {"config": TraceSelectConfig, "backend": SimpleRAGBackend,
            "agent": AgentConsensusPredictor, "context": ImpactAgentContext,
            "graph": LangGraphConsensusPredictor, "event": DriftEvent,
            "test": TestCase, "policy": policy}


def catalog(workload, subject):
    rng = random.Random(stable_seed(25092501, workload))
    return [{"test_id": f"{workload}_{i:02d}", "query": f"What is the verified code for {anchor} {subject}?",
             "intent": "fact_based_qa", "risk": rng.randint(1, 5),
             "dependencies": ["index", "retriever"], "oracle_type": "exact_requirement",
             "expected_properties": ["current required code present", "retired code absent"],
             "metadata": {"domain": workload, "source_documents": [f"doc_{anchor}"],
                          "topic": f"{anchor} {subject}", "reference_keywords": [anchor, *subject.split()]},
             "anchor": anchor, "subject": subject, "partition": "development" if i < 18 else "heldout",
             "baseline_value": f"legacy{anchor}"} for i, anchor in enumerate(ANCHORS)]


def prepare(source_root, policy_path):
    """Serialize all targets/interventions before executing any SUT output."""
    frozen = HERE / "frozen"
    if (frozen / "manifest.json").exists():
        raise RuntimeError("Frozen inputs already exist; use them without regeneration")
    catalogs = {w: catalog(w, s) for w, s in zip(WORKLOADS, SUBJECTS)}
    schedules, masks, fault_sets = {}, {}, {}
    for w in WORKLOADS:
        ids = [t["test_id"] for t in catalogs[w]]
        masks[w] = {regime: sorted(random.Random(stable_seed(25092504, w, regime)).sample(ids, 18))
                    for regime in REGIMES[:2]}
        schedules[w] = []
        for phase in ("development", "heldout"):
            cells = [(route, regime) for route in ROUTES for regime in REGIMES]
            random.Random(stable_seed(25092502, w, phase)).shuffle(cells)
            targets = [t["test_id"] for t in catalogs[w] if t["partition"] == phase]
            for route in ROUTES:
                fault_sets[f"{w}/{phase}/{route}"] = sorted(random.Random(stable_seed(25092503, w, phase, route)).sample(targets, 9))
            for route, regime in cells:
                schedules[w].append({"cycle": len(schedules[w]) + 1, "phase": phase,
                                     "route": route, "regime": regime, "target_ids": targets})
    write(frozen / "catalogs.json", catalogs)
    write(frozen / "schedule.json", schedules)
    write(frozen / "selector_masks.json", masks)
    write(frozen / "application_faults.json", fault_sets)
    sources = {path: file_hash(source_root / path) for path in SOURCE_FILES}
    sources["action_policy.py"] = file_hash(policy_path)
    write(frozen / "source_hashes.json", sources)
    files = ("catalogs.json", "schedule.json", "selector_masks.json", "application_faults.json", "source_hashes.json")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "panels": list(PANELS), "budget": K,
                "files": {name: file_hash(frozen / name) for name in files},
                "protocol_sha256": file_hash(HERE / "PROTOCOL.md"),
                "amendment_sha256": file_hash(HERE / "AMENDMENT_01.md"),
                "amendment_02_sha256": file_hash(HERE / "AMENDMENT_02.md"),
                "runner_sha256": file_hash(Path(__file__))}
    write(frozen / "manifest.json", manifest)
    print(json.dumps({"prepared": str(frozen), "manifest_sha256": file_hash(frozen / "manifest.json")}))


def verify_frozen(source_root, policy_path):
    frozen = HERE / "frozen"
    manifest = read(frozen / "manifest.json")
    for name, expected in manifest["files"].items():
        assert file_hash(frozen / name) == expected, ("frozen input changed", name)
    assert file_hash(HERE / "PROTOCOL.md") == manifest["protocol_sha256"]
    assert file_hash(HERE / "AMENDMENT_01.md") == manifest["amendment_sha256"]
    assert file_hash(HERE / "AMENDMENT_02.md") == manifest["amendment_02_sha256"]
    assert file_hash(__file__) == manifest["runner_sha256"], "Runner changed after preparation; document and refreeze before outcomes"
    hashes = read(frozen / "source_hashes.json")
    for name, expected in hashes.items():
        target = policy_path if name == "action_policy.py" else source_root / name
        assert file_hash(target) == expected, ("imported source changed", name)
    return {"catalogs": read(frozen / "catalogs.json"), "schedule": read(frozen / "schedule.json"),
            "masks": read(frozen / "selector_masks.json"), "faults": read(frozen / "application_faults.json")}


def document(test, value):
    return f"The verified code for {test['anchor']} {test['subject']} is {value}."


def source_record(test, route, value, updated):
    old = test["baseline_value"]
    if route == "document_corpus":
        return document(test, value)
    if route == "service_contract":
        return {"schema_version": 2 if updated else 1, "entity": test["anchor"],
                "required_value": value, "deprecated_value": old}
    return {"policy_version": 2 if updated else 1, "entity": test["anchor"],
            "current_rule": {"required_value": value}, "cached_rule": {"required_value": old}}


def materialize(test, route, record, old_document, inject_fault):
    """Explicit seeded application adapter defects; no predictor information."""
    if route == "document_corpus":
        # The changed corpus source exists, but a selective index refresh skips it.
        return old_document if inject_fault else record
    if route == "service_contract":
        # An old projection still reads the deprecated contract field.
        value = record["deprecated_value"] if inject_fault else record["required_value"]
    else:
        # A policy materializer erroneously propagates its cached rule.
        value = record["cached_rule" if inject_fault else "current_rule"]["required_value"]
    return document(test, value)


def fixture(catalog_rows, phase, route, target_ids, faulty_ids, path):
    baseline, intended, actual, expected_before, expected_after = {}, {}, {}, {}, {}
    before_sources, after_sources, routes_manifest, checks = {}, {}, [], []
    for test in catalog_rows:
        tid = test["test_id"]
        docid = test["metadata"]["source_documents"][0]
        updated = tid in target_ids
        current = f"current{route.split('_')[0]}{test['anchor']}" if updated else test["baseline_value"]
        old_document = document(test, test["baseline_value"])
        previous = source_record(test, route, test["baseline_value"], False)
        source = source_record(test, route, current, updated)
        before_sources[docid] = previous
        after_sources[docid] = source
        baseline[docid] = old_document
        intended[docid] = document(test, current)
        actual[docid] = materialize(test, route, source, old_document, tid in faulty_ids)
        expected_before[tid] = {"required": test["baseline_value"], "forbidden": [current] if updated else []}
        expected_after[tid] = {"required": current, "forbidden": [test["baseline_value"]] if updated else []}
        ext = "txt" if route == "document_corpus" else "json"
        for version, payload in (("baseline", previous), ("changed", source)):
            target = path / "artifacts" / version / f"{docid}.{ext}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if ext == "txt":
                target.write_text(payload + "\n", encoding="utf-8")
            else:
                write(target, payload)
        routes_manifest.append({"test_id": tid, "route": route, "source_path": f"artifacts/changed/{docid}.{ext}",
                                "changed": updated, "materialized_path": f"backend/changed/{docid}.txt"})
        # These adapter invariants do not define the oracle or policy inputs.
        expected_materialization = old_document if tid in faulty_ids else intended[docid]
        assert actual[docid] == expected_materialization
        checks.append({"test_id": tid, "seeded_fault": tid in faulty_ids, "changed": updated,
                       "adapter_materialization_valid": actual[docid] == expected_materialization})
    for version, docs in (("baseline", baseline), ("changed", actual), ("control", baseline), ("intended", intended)):
        for docid, content in docs.items():
            dest = path / "backend" / version / f"{docid}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content + "\n", encoding="utf-8")
    write(path / "expected_contracts.json", {"baseline": expected_before, "changed": expected_after})
    write(path / "route_manifest.json", routes_manifest)
    write(path / "adapter_checks.json", checks)
    # The predictor observes intended source artifacts, not faulty materialization.
    encode = lambda x: x if isinstance(x, str) else json.dumps(x, sort_keys=True)
    return {"previous_docs": {k: encode(v) for k, v in before_sources.items()},
            "current_docs": {k: encode(v) for k, v in after_sources.items()},
            "expected_before": expected_before, "expected_after": expected_after}


class IntervenedCore:
    """Regime fixture acts on native selector only, never on fault/oracle data."""
    def __init__(self, native, regime, mask):
        self.native, self.regime, self.mask = native, regime, frozenset(mask)
        self.budget_k = native.budget_k
        self.audit = {}

    def predict(self, context):
        self.native.budget_k = self.budget_k
        artifact = self.native.predict(context)
        original = artifact.to_dict()
        if self.regime == "admission_limited":
            artifact.candidate_test_ids = [t for t in artifact.candidate_test_ids if t not in self.mask]
        elif self.regime == "critic_associated" and self.native.critic_enabled:
            artifact.per_test_scores = {tid: max(0., value - (.40 if tid in self.mask else 0.))
                                        for tid, value in artifact.per_test_scores.items()}
        candidates = set(artifact.candidate_test_ids)
        artifact.ranked_test_ids = sorted((t for t in candidates if artifact.per_test_scores[t] >= .15),
            key=lambda t: (artifact.per_test_scores[t], max(s.get(t, 0.) for s in artifact.component_scores.values()), t), reverse=True)
        thresholded = [t for t in artifact.ranked_test_ids if artifact.per_test_scores[t] >= self.native.threshold]
        cap = max(1, min(int(.4 * len(candidates)), len(thresholded))) if thresholded else 0
        artifact.selected_test_ids_at_budget = thresholded[:cap]
        artifact.selected_test_ids = thresholded[:cap]
        self.audit = {"regime": self.regime, "mask_ids": sorted(self.mask), "critic_enabled": self.native.critic_enabled,
                      "native_artifact": original, "intervened_fields": {key: artifact.to_dict()[key] for key in
                      ("candidate_test_ids", "ranked_test_ids", "selected_test_ids_at_budget", "selected_test_ids", "per_test_scores")},
                      "trace_scope": "Native messages/explanations describe pre-intervention calculation; altered fields are explicit here."}
        # Mask/regime are evaluator-only: do not place them in policy artifact fields.
        return artifact


def predictions(runtime, tests, source_context, changed_ids, cycle, regime, mask, memory, workload):
    cfg = runtime["config"](top_k_docs=1)
    events = [runtime["event"]("index", .7, {"changed_document_ids": sorted(changed_ids)})]
    context = runtime["context"](tests=tests, drift_events=events, changed_document_ids=set(changed_ids),
        previous_docs=source_context["previous_docs"], current_docs=source_context["current_docs"], cycle_index=cycle, budget_k=K)
    make = lambda critic: IntervenedCore(runtime["agent"]("agent_consensus", cfg, WEIGHTS, .36, K, critic), regime, mask)
    base_core, no_critic = make(True), make(False)
    graph = runtime["graph"]("agent_graph", cfg, WEIGHTS, .36, K, True)
    graph.core = make(True)
    graph.configure_feedback(case_study_id=workload, system_label=workload,
                             false_negative_memory=memory, ablation_component_weights={})
    base = base_core.predict(context)
    outputs = {"agent": base.to_dict(), "no_critic": no_critic.predict(context).to_dict(), "graph": graph.predict(context).to_dict()}
    return outputs, {"agent": base_core.audit, "no_critic": no_critic.audit, "graph_core": graph.core.audit}


def memory_update(prior, tests, actual_base_selection, truth):
    # Exact original memory decay and key construction, confirmed fault strength=1.
    memory = {k: round(v * .5, 6) for k, v in prior.items() if v * .5 >= .10}
    missed = set(truth) - set(actual_base_selection)
    for test in tests:
        if test.test_id not in missed:
            continue
        topic = str(test.metadata.get("topic", "")).lower()
        keys = [f"test:{test.test_id}", f"intent:{test.intent}", *[f"doc:{d}" for d in test.metadata["source_documents"]]]
        if topic:
            keys.append(f"topic:{topic}")
            keys.extend(f"topic_token:{t}" for t in topic.replace("-", " ").split() if len(t) > 4)
        for key in keys:
            memory[key] = round(memory.get(key, 0.) + 2., 6)
    return memory


def requirement_oracle(answer, contract):
    # Independent output assertion: no fault IDs, selectors, scores or retrieval IDs.
    tokens = set(re.findall(r"[a-z]+", answer.lower()))
    return contract["required"].lower() in tokens and all(t.lower() not in tokens for t in contract["forbidden"])


def oracle_checks():
    c = {"required": "newvalue", "forbidden": ["oldvalue"]}
    assert requirement_oracle("The code is newvalue.", c)
    assert not requirement_oracle("The code is oldvalue.", c)
    assert not requirement_oracle("newvalue and oldvalue", c)
    assert not requirement_oracle("notnewvalue", c)


def backend_fingerprint(backend):
    return {"vocabulary_sha256": digest(sorted((word, int(index)) for word, index in backend.vectorizer.vocabulary_.items())),
            "idf_sha256": digest(backend.vectorizer.idf_.tolist()),
            "full_chunks_sha256": digest([{"id": c.chunk_id, "title": c.title, "content": c.content} for c in backend.chunks]),
            "vocabulary_size": len(backend.vectorizer.vocabulary_), "chunk_count": len(backend.chunks)}


def execute(runtime, rows, source_context, panel, phase, route, path):
    """Run all inputs anew. This function is called only AFTER selection commit."""
    backends = {}
    fingerprints = {}
    for version in ("baseline", "changed", "control"):
        backend = runtime["backend"](path / "backend" / version)
        backend.build_index()
        backends[version] = backend
        fingerprints[version] = backend_fingerprint(backend)
    records, truth = [], set()
    for test in rows:
        tid = test["test_id"]
        seed = stable_seed(panel, tid, phase, route)
        output = {v: b.run(test["query"], "full", "controlled-tfidf-v1", tid, top_k=1, seed=seed).to_dict()
                  for v, b in backends.items()}
        before = requirement_oracle(output["baseline"]["answer"], source_context["expected_before"][tid])
        after = requirement_oracle(output["changed"]["answer"], source_context["expected_after"][tid])
        control = requirement_oracle(output["control"]["answer"], source_context["expected_before"][tid])
        equal_answer = output["baseline"]["answer"] == output["control"]["answer"]
        # Retrieved source paths differ by version directory; compare semantic payload.
        retrieval_key = lambda result: [(d["doc_id"], d["title"], d["content"], d["score"]) for d in result["retrieved_docs"]]
        equal_retrieval = retrieval_key(output["baseline"]) == retrieval_key(output["control"])
        if before and not after:
            truth.add(tid)
        records.append({"test_id": tid, "seed": seed, "baseline_pass": before, "changed_pass": after,
                        "control_pass": control, "control_answer_equal": equal_answer,
                        "control_retrieval_equal": equal_retrieval, "regression": before and not after,
                        "outputs": output})
    write(path / "backend_fingerprints.json", fingerprints)
    write(path / "raw_outputs.json", records)
    return frozenset(truth), records


def decisions(policy, history, current, fitted_component):
    assert not current.impacted, "Current labels must not be provided to policy"
    universe, scores = policy.component_score_maps(current)
    output = {"base": {"ids": policy.base_selection(current, K), "action": "no_change", "audit": {}},
              "always_recovery": {"ids": policy.graph_selection(current, K), "action": "use_graph", "audit": {}}}
    if fitted_component is not None:
        output["development_component"] = {"ids": policy.sort_by_score(scores[fitted_component], universe)[:K],
                                           "action": fitted_component, "audit": {"fit_phase": "development_only"}}
    else:
        for component in policy.COMPONENTS:
            output[f"development_candidate_{component}"] = {"ids": policy.sort_by_score(scores[component], universe)[:K],
                                                            "action": component, "audit": {"not_fitted_yet": True}}
    for name, route, stage in (("history_only", False, False), ("route_only", True, False), ("route_stage", True, True)):
        choice = policy.choose_replay(history, current, K, match_route=route, use_stage=stage)
        output[name] = {"ids": policy.action_selection(current, K, choice.action), "action": choice.action, "audit": choice.audit}
    for name, result in output.items():
        policy.validate_selection(current, K, result["ids"], label=name)
    policy.validate_action_portfolio(current, K)
    return output


def run(args, source_root, policy_path):
    frozen = verify_frozen(source_root, policy_path)
    if args.command == "evaluate":
        acknowledgement = read(HERE / "review_acknowledgement.json")
        assert acknowledgement["approved_for_heldout"] is True
        assert acknowledgement["protocol_sha256"] == file_hash(HERE / "PROTOCOL.md")
        assert acknowledgement["amendment_sha256"] == file_hash(HERE / "AMENDMENT_01.md")
        assert acknowledgement["amendment_02_sha256"] == file_hash(HERE / "AMENDMENT_02.md")
    root = Path(args.output_dir).resolve()
    if (root / "run_manifest.json").exists():
        raise RuntimeError("Use a fresh output directory; prior execution may not be overwritten")
    runtime = load_runtime(source_root, policy_path)
    policy = runtime["policy"]
    oracle_checks()
    versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    write(root / "environment.json", {"python": sys.version, "platform": platform.platform(), "pythonhashseed": os.environ.get("PYTHONHASHSEED"), "packages": dict(sorted(versions.items()))})
    write(root / "run_manifest.json", {"started_utc": datetime.now(timezone.utc).isoformat(), "command": args.command,
                                     "frozen_manifest_sha256": file_hash(HERE / "frozen" / "manifest.json"),
                                     "runner_sha256": file_hash(__file__), "source_hashes": read(HERE / "frozen" / "source_hashes.json")})
    metric_rows, cell_rows, frozen_components = [], [], []
    for panel in PANELS:
        for workload in WORKLOADS:
            rows = frozen["catalogs"][workload]
            tests = [runtime["test"](**{k: v for k, v in row.items() if k in ("test_id", "query", "intent", "risk", "dependencies", "oracle_type", "expected_properties", "metadata")}) for row in rows]
            history, memory, development_totals = [], {}, Counter()
            fitted_component = None
            routes_seen = Counter()
            for cell in frozen["schedule"][workload]:
                cycle, phase, route, regime = (cell[k] for k in ("cycle", "phase", "route", "regime"))
                if phase == "heldout" and args.command == "development":
                    break
                if phase == "heldout" and fitted_component is None:
                    fitted_component = max(policy.COMPONENTS, key=lambda c: (development_totals[c], -list(policy.COMPONENTS).index(c)))
                    fit = {"panel": panel, "workload": workload, "component": fitted_component,
                           "development_totals": dict(development_totals), "frozen_before_cycle": cycle}
                    frozen_components.append(fit)
                    write(root / str(panel) / workload / "frozen_component.json", fit)
                path = root / str(panel) / workload / f"cycle_{cycle:02d}"
                fault_ids = frozen["faults"][f"{workload}/{phase}/{route}"]
                context = fixture(rows, phase, route, cell["target_ids"], fault_ids, path)
                changed_ids = {t["metadata"]["source_documents"][0] for t in rows if t["test_id"] in cell["target_ids"]}
                mask = frozen["masks"][workload].get(regime, [])
                preds, transformation_audits = predictions(runtime, tests, context, changed_ids, cycle, regime, mask, memory, workload)
                write(path / "evaluator_intervention_audit.json", transformation_audits)
                current = policy.Transition(workload, cycle, tuple(sorted(changed_ids)), route, frozenset(), preds)
                chosen = decisions(policy, history, current, fitted_component)
                repeated = decisions(policy, history, current, fitted_component)
                assert chosen == repeated, "Non-deterministic same-input decision"
                write(path / "predictions.json", preds)
                # Current impacted remains empty here; all choices are irrevocably persisted.
                selection_record = {"history_cycles": [t.cycle for t in history], "current_labels": [],
                                    "route": route, "methods": chosen,
                                    "prediction_sha256": digest(preds), "same_input_decisions_equal": chosen == repeated}
                write(path / "selection_commit.json", selection_record)
                commit_hash = file_hash(path / "selection_commit.json")
                write(path / "chronology.json", [{"sequence": 1, "event": "all_selections_committed", "sha256": commit_hash}])
                truth, outputs = execute(runtime, rows, context, panel, phase, route, path)
                evaluated = replace(current, impacted=truth)
                diagnosis = policy.failure_diagnosis(evaluated, K)
                assert file_hash(path / "selection_commit.json") == commit_hash
                first_route = routes_seen[(phase, route)] == 0
                routes_seen[(phase, route)] += 1
                cell_record = {"panel": panel, "workload": workload, "cycle": cycle, "phase": phase, "route": route, "regime": regime,
                               "first_heldout_transition": phase == "heldout" and cycle == 10,
                               "first_route_pattern": first_route, "impacted_count": len(truth),
                               "baseline_failures": sum(not r["baseline_pass"] for r in outputs),
                               "benign_failures": sum(not r["changed_pass"] and r["test_id"] not in fault_ids for r in outputs),
                               "seeded_faults_not_revealed": len(set(fault_ids) - set(truth)),
                               "unchanged_control_failures": sum(not r["control_answer_equal"] or not r["control_retrieval_equal"] or not r["control_pass"] for r in outputs),
                               **{s: diagnosis["stage_counts"].get(s, 0) for s in policy.STAGE_ORDER},
                               "candidate_count": len(preds["agent"]["candidate_test_ids"]), "selection_commit_sha256": commit_hash}
                cell_rows.append(cell_record)
                write(path / "evaluation.json", {"cell": cell_record, "regressions": sorted(truth), "diagnosis": diagnosis,
                                                 "selection_commit_sha256": commit_hash})
                for name, result in chosen.items():
                    metric = policy.evaluate(result["ids"], truth)
                    delta = policy.delta_vs_base(result["ids"], chosen["base"]["ids"], truth)
                    metric_rows.append({k: cell_record[k] for k in ("panel", "workload", "cycle", "phase", "route", "regime", "first_heldout_transition", "first_route_pattern")} |
                                       {"method": name, "action": result["action"], **metric, **delta})
                    if phase == "development" and name.startswith("development_candidate_"):
                        development_totals[name.removeprefix("development_candidate_")] += metric["tp"]
                # Label release follows every current method's choice and evaluation.
                memory = memory_update(memory, tests, chosen["base"]["ids"], truth)
                history.append(evaluated)
                write(path / "chronology.json", [{"sequence": 1, "event": "all_selections_committed", "sha256": commit_hash},
                     {"sequence": 2, "event": "all_outputs_executed_and_evaluated", "raw_sha256": file_hash(path / "raw_outputs.json")},
                     {"sequence": 3, "event": "labels_released_to_history", "history_cycles": [t.cycle for t in history]}])
                print(json.dumps({"panel": panel, "workload": workload, "cycle": cycle, "phase": phase, "diagnosis": diagnosis["stage_counts"]}), flush=True)
    write_csv(root / "all_metrics.csv", metric_rows)
    write_csv(root / "all_cells.csv", cell_rows)
    write(root / "fitted_components.json", frozen_components)
    summarize(root, metric_rows, cell_rows)


def summarize(root, metrics, cells):
    heldout = [r for r in metrics if r["phase"] == "heldout"]
    grouped = defaultdict(list)
    for row in heldout:
        for axis in ("overall", "workload", "route", "regime", "route_regime", "first_heldout_transition", "first_route_pattern"):
            value = "all" if axis == "overall" else f"{row['route']}/{row['regime']}" if axis == "route_regime" else str(row[axis])
            grouped[(row["panel"], axis, value, row["method"])].append(row)
    summaries = []
    for (panel, axis, value, method), rows in sorted(grouped.items()):
        tp = sum(r["tp"] for r in rows)
        selected = sum(r["selected_count"] for r in rows)
        impacted = sum(r["impacted_count"] for r in rows)
        p, r = tp / selected, tp / impacted if impacted else 1.
        summaries.append({"panel": panel, "axis": axis, "value": value, "method": method, "cells": len(rows), "tp": tp,
                          "selected_count": selected, "impacted_count": impacted, "precision": p, "recall": r,
                          "f1": 2*p*r/(p+r) if p+r else 0., "recovered_tp": sum(r["recovered_tp"] for r in rows),
                          "lost_tp": sum(r["lost_tp"] for r in rows), "net_tp": sum(r["net_tp"] for r in rows)})
    write_csv(root / "heldout_summary.csv", summaries)
    interactions = []
    for panel in PANELS:
        for method in METHODS:
            means = {(route, regime): sum(x["net_tp"] for x in heldout if x["panel"] == panel and x["method"] == method and x["route"] == route and x["regime"] == regime) / 3
                     for route in ROUTES for regime in REGIMES}
            for route in ROUTES[1:]:
                for regime in REGIMES[:2]:
                    contrast = means[(route, regime)] - means[(route, "below_cutoff")] - means[("document_corpus", regime)] + means[("document_corpus", "below_cutoff")]
                    interactions.append({"panel": panel, "method": method, "route_contrast": route + " - document_corpus",
                                         "regime_contrast": regime + " - below_cutoff", "net_tp_difference_of_differences": contrast})
    write_csv(root / "descriptive_interactions.csv", interactions)
    checks = {"cell_count": len(cells), "heldout_cells": sum(c["phase"] == "heldout" for c in cells),
              "baseline_failures": sum(c["baseline_failures"] for c in cells), "benign_failures": sum(c["benign_failures"] for c in cells),
              "unrevealed_seeded_faults": sum(c["seeded_faults_not_revealed"] for c in cells),
              "unchanged_control_failures": sum(c["unchanged_control_failures"] for c in cells),
              "all_selection_counts_exact": all(m["selected_count"] == K for m in metrics)}
    write(root / "checks.json", checks)
    print(json.dumps(checks), flush=True)


def compare_runs(first, second):
    deterministic_files = ("all_metrics.csv", "heldout_summary.csv", "all_cells.csv", "descriptive_interactions.csv", "fitted_components.json", "checks.json")
    failures = [name for name in deterministic_files if file_hash(first / name) != file_hash(second / name)]
    audited = 0
    for path in sorted(first.glob("[0-9]*/*/cycle_*")):
        relative = path.relative_to(first)
        other = second / relative
        for name in ("selection_commit.json", "predictions.json", "backend_fingerprints.json", "evaluation.json", "raw_outputs.json"):
            a, b = read(path / name), read(other / name)
            if name == "raw_outputs.json":
                # Telemetry may vary and does not affect answers, labels or selection.
                for records in (a, b):
                    for record in records:
                        for output in record["outputs"].values():
                            for key in ("latency_ms", "energy_wh", "cost_usd"):
                                output.pop(key, None)
            if a != b:
                failures.append(str(relative / name))
            audited += 1
    result = {"independent_execution": True, "checked_cell_files": audited,
              "summary_files": len(deterministic_files), "mismatches": failures, "pass": not failures}
    write(HERE / "independent_rerun_comparison.json", result)
    print(json.dumps(result))
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "development", "evaluate", "compare"))
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--policy-script", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE / "execution_1")
    parser.add_argument("--first", type=Path)
    parser.add_argument("--second", type=Path)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Run with PYTHONHASHSEED=0 to fix legacy set traversal and tie explanations")
    if args.command == "compare":
        compare_runs(args.first, args.second)
        return
    repo = next((p for p in HERE.parents if (p / "artifact_packages").exists()), None)
    source_root = args.source_root or repo / "artifact_packages" / "trace_select_artifact_anonymous"
    policy_path = args.policy_script or repo / "overleaf-paper" / "scripts" / "run_diagnosis_guided_pilot.py"
    if args.command == "prepare":
        prepare(source_root, policy_path)
    else:
        run(args, source_root, policy_path)


if __name__ == "__main__":
    main()
