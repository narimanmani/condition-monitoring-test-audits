from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass(frozen=True)
class TraceSelectConfig:
    semantic_alpha: float = 0.6
    oracle_samples_k: int = 5
    oracle_accept_threshold: float = 0.42
    evaluator_keyword_weight: float = 0.35
    pbg_edge_lambda: float = 0.5
    drift_tau_delta: float = 0.15
    drift_tau_exposure: float = 0.5
    prioritization_lambda_energy: float = 0.02
    prioritization_lambda_time: float = 0.01
    centroid_distance_threshold: float = 0.9
    top_k_docs: int = 3
    seed: int = 7

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)



