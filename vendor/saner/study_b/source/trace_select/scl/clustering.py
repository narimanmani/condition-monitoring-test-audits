from __future__ import annotations

import math
from typing import Dict, List, Tuple


class BehaviorClustering:
    '''
    Lightweight centroid-based clustering for stable behavior IDs.
    '''

    def __init__(self, threshold: float = 0.9) -> None:
        self.threshold = threshold

    @staticmethod
    def distance(a: List[float], b: List[float]) -> float:
        if not a or not b:
            return 999.0
        length = min(len(a), len(b))
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(length)))

    def assign_node_id(
        self,
        vector: List[float],
        label_hint: str,
        existing_centroids: Dict[str, List[float]],
    ) -> Tuple[str, List[float]]:
        best_id = None
        best_distance = None
        for node_id, centroid in existing_centroids.items():
            dist = self.distance(vector, centroid)
            if best_distance is None or dist < best_distance:
                best_distance = dist
                best_id = node_id

        if best_id is not None and best_distance is not None and best_distance <= self.threshold:
            centroid = existing_centroids[best_id]
            updated = [
                (old + new) / 2.0
                for old, new in zip(centroid, vector)
            ]
            return best_id, updated

        new_id = f"behavior_{label_hint}_{len(existing_centroids) + 1}"
        return new_id, vector


