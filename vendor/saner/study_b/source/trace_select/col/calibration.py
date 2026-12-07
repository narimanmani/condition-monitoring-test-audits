from __future__ import annotations

from typing import List


class ThresholdCalibrator:
    def quantile_threshold(self, scores: List[float], beta: float = 0.95) -> float:
        if not scores:
            return 0.5
        sorted_scores = sorted(scores)
        idx = min(int(beta * (len(sorted_scores) - 1)), len(sorted_scores) - 1)
        return sorted_scores[idx]


