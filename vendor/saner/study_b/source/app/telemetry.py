from __future__ import annotations

from typing import Tuple


MODE_PROFILES = {
    "full": {"latency_ms": 2200.0, "energy_wh": 4.5, "cost_usd": 0.18, "stochasticity": 1.0},
    "light": {"latency_ms": 1200.0, "energy_wh": 2.0, "cost_usd": 0.08, "stochasticity": 0.8},
    "cached": {"latency_ms": 250.0, "energy_wh": 0.2, "cost_usd": 0.01, "stochasticity": 0.2},
}


def estimate_profile(mode: str, answer_len: int = 200, doc_count: int = 3) -> Tuple[float, float, float]:
    profile = MODE_PROFILES.get(mode, MODE_PROFILES["full"])
    scale = 1.0 + (answer_len / 4000.0) + (doc_count / 50.0)
    return (
        profile["latency_ms"] * scale,
        profile["energy_wh"] * scale,
        profile["cost_usd"] * scale,
    )


def stochasticity_for_mode(mode: str) -> float:
    return MODE_PROFILES.get(mode, MODE_PROFILES["full"])["stochasticity"]



