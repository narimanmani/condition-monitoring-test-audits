"""Versioned inputs and reference execution for the review experiment."""

from __future__ import annotations

from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from run import DATA_PATH, CONFIG_PATH, check_fixture, fixture, phase_schedule
from common import ChangeView, ROUTES, ROOT, Scenario, digest, read_json, seed
from subjects import catalog, document_items, monitoring_items

DESIGN_PATH = HERE / "design.json"
OUTPUT = HERE / "outputs"


def extended_history(
    items: list, subject: str, id_: int | str, steps: int, profile_probability: float, window: str | None = None,
) -> list[Scenario]:
    sequence = f"{subject}-review-{id_}"
    groups = sorted({item.group for item in items})
    key_group = {item.key: item.group for item in items}
    group_random = random.Random(seed("review persistent profiles", sequence))
    preferred = dict(zip(ROUTES, group_random.sample(groups, len(ROUTES)), strict=True))
    routes = [ROUTES[index % len(ROUTES)] for index in range(steps)]
    group_random.shuffle(routes)
    scenarios = []
    for index, route in enumerate(routes, 1):
        change_random = random.Random(seed("review declared artifacts", sequence, index))
        draw, random_profile = change_random.random(), change_random.choice(groups)
        focus = preferred[route] if draw < profile_probability else random_profile
        owned = sorted(key for key, group in key_group.items() if group == focus)
        others = sorted(key for key, group in key_group.items() if group != focus)
        declared = tuple(sorted(change_random.sample(owned, 2) + change_random.sample(others, 4)))
        affected = tuple(sorted(set(declared) | set(owned)))
        fault_random = random.Random(seed("review seeded faults", sequence, index))
        seeded = () if index % 5 == 0 else tuple(sorted(fault_random.sample(affected, 3)))
        view = ChangeView(f"{sequence}-{index:02d}", subject, route, index, declared, focus)
        scenarios.append(Scenario(view, sequence, window, affected, seeded))
    return scenarios


def schedule(
    mode: str, design: dict, source_config: dict, data: dict, profile_probability: float | None = None,
) -> dict[str, list[list[Scenario]]]:
    probability = design["profile_probability"] if profile_probability is None else profile_probability
    docs, monitors = document_items(), monitoring_items(data["channels"])
    if mode == "wall":
        doc = phase_schedule("evaluation", source_config, data)["document"]
        monitor_per_cohort = design["wall_monitor_per_cohort"]
    else:
        number = design["new_document_histories"]
        monitor_per_cohort = design["modeled_monitor_per_cohort"]
        if mode == "persistence":
            number = design["persistence_subset_document_histories"]
            monitor_per_cohort = design["persistence_subset_monitor_per_cohort"]
        start = design["new_document_seed_first"]
        doc = [
            extended_history(docs, "document", key, source_config["document_steps"], probability)
            for key in range(start, start + number)
        ]
    monitor = [
        extended_history(monitors, "monitoring", f"{window}-{i:02}", source_config["monitoring_steps"],
                         probability, window)
        for window in design["monitoring_cohorts"]
        for i in range(1, monitor_per_cohort + 1)
    ]
    return {"monitoring": monitor, "document": doc}


def inputs() -> tuple[dict, dict, dict, dict]:
    return (
        read_json(DESIGN_PATH), read_json(CONFIG_PATH), read_json(DATA_PATH),
        read_json(ROOT / "outputs" / "pilot_ingress" / "timing_estimates.json"),
    )


def reference(scenario: Scenario, app) -> tuple[set[str], dict]:
    rows, status = check_fixture(scenario, app)
    if status["reference_failures"] or status["unplanned_failures"]:
        raise RuntimeError(f"Invalid reference outcomes for {scenario.view.case}: {status}")
    failed = {name for name, row in rows.items() if row["changed_failed"]}
    return failed, status


def cache_key(scenario: Scenario) -> str:
    return digest(scenario.record())


def test_catalogs(data: dict) -> dict:
    return {
        "document": catalog(document_items(), monitor=False),
        "monitoring": catalog(monitoring_items(data["channels"]), monitor=True),
    }
