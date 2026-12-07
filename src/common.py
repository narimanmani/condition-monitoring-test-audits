from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "saner" / "study_b" / "source"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed(*parts: Any) -> int:
    return int(digest(parts)[:16], 16)


@dataclass(frozen=True)
class Item:
    key: str
    group: str
    label: str


@dataclass(frozen=True)
class TestSpec:
    name: str
    item: str
    group: str
    variant: int
    description: str

    @property
    def links(self) -> tuple[str, str]:
        return (f"key_{self.item}", f"profile_{self.group}")


@dataclass(frozen=True)
class ChangeView:
    case: str
    subject: str
    route: str
    index: int
    declared: tuple[str, ...]
    group: str


@dataclass(frozen=True)
class Scenario:
    view: ChangeView
    sequence: str
    window: str | None
    affected: tuple[str, ...]
    seeded: tuple[str, ...]

    def record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Verdict:
    failed: bool
    expected: dict
    observed: dict


ROUTES = ("corpus", "contract", "policy")


def make_sequence(items: list[Item], subject: str, identifier: int | str, steps: int,
                  phase: str, window: str | None = None) -> list[Scenario]:
    """Pre-generate fault seeds independently of all rankings and responses."""
    seq = f"{subject}-{phase}-{identifier}"
    groups = sorted({item.group for item in items})
    plan_rng = random.Random(seed("declared changes", seq))
    schedule = [ROUTES[index % len(ROUTES)] for index in range(steps)]
    plan_rng.shuffle(schedule)
    route_groups = dict(zip(ROUTES, plan_rng.sample(groups, len(ROUTES)), strict=True))
    scenarios = []
    keys = sorted(item.key for item in items)
    for index, route in enumerate(schedule, 1):
        focus = route_groups[route] if plan_rng.random() < 0.65 else plan_rng.choice(groups)
        owned = sorted(item.key for item in items if item.group == focus)
        others = [key for key in keys if key not in owned]
        declared = tuple(sorted(plan_rng.sample(owned, min(2, len(owned))) + plan_rng.sample(others, 4)))
        affected = tuple(sorted(set(declared) | set(owned)))
        fault_rng = random.Random(seed("seeded software defects", seq, index))
        seeded = tuple(sorted(fault_rng.sample(affected, 3))) if index % 5 else ()
        view = ChangeView(f"{seq}-{index:02d}", subject, route, index, declared, focus)
        scenarios.append(Scenario(view, seq, window, affected, seeded))
    return scenarios
