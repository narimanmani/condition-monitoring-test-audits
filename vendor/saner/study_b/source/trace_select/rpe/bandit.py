from __future__ import annotations

from typing import Dict


class SimpleBanditModel:
    '''
    Deterministic scoring model compatible with later replacement by LinUCB.
    '''

    def predict_failure_probability(self, features: Dict[str, float]) -> float:
        risk = features["risk"] / 5.0
        recent_failure_rate = features["recent_failure_rate"]
        drift = min(features["drift_exposure"], 1.5) / 1.5
        usage = features["usage_percentile"]
        time_penalty = 1.0 / (1.0 + features["time_since_last_fail"])
        score = (
            0.35 * risk
            + 0.30 * recent_failure_rate
            + 0.20 * drift
            + 0.10 * usage
            + 0.05 * time_penalty
        )
        return max(0.01, min(0.99, score))


