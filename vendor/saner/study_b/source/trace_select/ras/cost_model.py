from __future__ import annotations

from app.telemetry import estimate_profile


MODE_TO_PIPELINE_MODE = {
    "cached": "cached",
    "cpu": "light",
    "gpu": "full",
    "full-fidelity": "full",
}


class CostModel:
    """Maps scheduler execution modes to pipeline profiles."""

    def estimate(self, mode: str) -> tuple[float, float, float]:
        pipeline_mode = MODE_TO_PIPELINE_MODE.get(mode, "full")
        runtime_ms, energy_wh, cost_usd = estimate_profile(mode=pipeline_mode, answer_len=160, doc_count=3)
        if mode == "gpu":
            return runtime_ms * 0.8, energy_wh * 1.25, cost_usd * 1.5
        if mode == "full-fidelity":
            return runtime_ms * 1.1, energy_wh * 1.1, cost_usd * 1.1
        return runtime_ms, energy_wh, cost_usd

    def pipeline_mode(self, mode: str) -> str:
        return MODE_TO_PIPELINE_MODE.get(mode, "full")


