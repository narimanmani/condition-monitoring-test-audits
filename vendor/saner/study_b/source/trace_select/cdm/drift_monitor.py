from __future__ import annotations

import math
from typing import Dict, Iterable, List

from app.config import TraceSelectConfig
from trace_select.models import DependencyFingerprint, DriftEvent
from trace_select.scl.pbg import PromptBehaviorGraph


class DriftMonitor:
    """Compares dependency fingerprints and scopes drift to behavior modes."""

    def __init__(self, config: TraceSelectConfig) -> None:
        self.config = config

    @staticmethod
    def _vector_distance(a: List[float], b: List[float]) -> float:
        length = max(len(a), len(b))
        pa = a + [0.0] * (length - len(a))
        pb = b + [0.0] * (length - len(b))
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(pa, pb)))

    @staticmethod
    def _distribution_shift(a: List[float], b: List[float]) -> float:
        length = max(len(a), len(b))
        pa = a + [0.0] * (length - len(a))
        pb = b + [0.0] * (length - len(b))
        return sum(abs(x - y) for x, y in zip(pa, pb)) / max(length, 1)

    @staticmethod
    def _document_diff(old: DependencyFingerprint, new: DependencyFingerprint) -> Dict[str, object]:
        old_hashes = dict(old.metadata.get("doc_hashes", {}))
        new_hashes = dict(new.metadata.get("doc_hashes", {}))
        if not old_hashes and not new_hashes:
            return {}
        old_ids = set(old_hashes)
        new_ids = set(new_hashes)
        added = sorted(new_ids - old_ids)
        removed = sorted(old_ids - new_ids)
        changed = sorted(doc_id for doc_id in old_ids & new_ids if old_hashes[doc_id] != new_hashes[doc_id])
        total = max(len(old_ids | new_ids), 1)
        return {
            "changed_document_ids": changed,
            "added_document_ids": added,
            "removed_document_ids": removed,
            "changed_document_count": len(changed),
            "added_document_count": len(added),
            "removed_document_count": len(removed),
            "changed_document_fraction": (len(changed) + len(added) + len(removed)) / total,
        }

    def compare_one(self, old: DependencyFingerprint, new: DependencyFingerprint) -> DriftEvent:
        version_changed = 1.0 if old.version_hash != new.version_hash else 0.0
        mean_shift = self._vector_distance(old.embedding_mean, new.embedding_mean)
        cov_shift = self._vector_distance(old.embedding_cov_diag, new.embedding_cov_diag)
        ranking_shift = self._distribution_shift(old.ranking_distribution, new.ranking_distribution)
        norm_mean_shift = math.log1p(mean_shift)
        norm_cov_shift = math.log1p(cov_shift)
        doc_diff = self._document_diff(old, new)
        doc_shift = float(doc_diff.get("changed_document_fraction", 0.0))
        score = version_changed + 0.12 * norm_mean_shift + 0.12 * norm_cov_shift + 0.12 * ranking_shift + 0.6 * doc_shift
        return DriftEvent(
            dependency_name=new.dependency_name,
            drift_score=score,
            details={
                "version_changed": version_changed,
                "mean_shift": mean_shift,
                "cov_shift": cov_shift,
                "ranking_shift": ranking_shift,
                "normalized_mean_shift": norm_mean_shift,
                "normalized_cov_shift": norm_cov_shift,
                "doc_shift": doc_shift,
                "canary_count": new.canary_count,
                **doc_diff,
                "old_version_hash": old.version_hash,
                "new_version_hash": new.version_hash,
                "old_corpus_path": old.metadata.get("corpus_path"),
                "new_corpus_path": new.metadata.get("corpus_path"),
                "old_index_version": old.metadata.get("index_version"),
                "new_index_version": new.metadata.get("index_version"),
            },
        )

    def compare_all(
        self,
        previous: Dict[str, DependencyFingerprint],
        current: Dict[str, DependencyFingerprint],
    ) -> List[DriftEvent]:
        events: List[DriftEvent] = []
        for dependency_name, new_fp in current.items():
            old_fp = previous.get(dependency_name)
            if old_fp is None:
                events.append(
                    DriftEvent(
                        dependency_name=dependency_name,
                        drift_score=1.0,
                        details={"reason": "new_dependency", "canary_count": new_fp.canary_count},
                    )
                )
                continue
            events.append(self.compare_one(old_fp, new_fp))
        return events

    def scope_to_behavior_modes(self, events: Iterable[DriftEvent], pbg: PromptBehaviorGraph) -> List[DriftEvent]:
        scoped: List[DriftEvent] = []
        for event in events:
            scoped.append(
                DriftEvent(
                    dependency_name=event.dependency_name,
                    drift_score=event.drift_score,
                    details=dict(event.details),
                    impacted_behavior_modes=pbg.nodes_for_dependency(event.dependency_name),
                )
            )
        return scoped


