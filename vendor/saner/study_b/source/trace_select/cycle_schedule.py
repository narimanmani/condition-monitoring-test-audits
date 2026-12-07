from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class CycleSelection:
    cycle_index: int
    corpus_path: Path
    index_version: str


def parse_schedule_arg(raw: str | None) -> List[str]:
    if raw is None:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def normalize_schedule(values: Sequence[str], cycles: int, fallback: str) -> List[str]:
    if not values:
        return [fallback for _ in range(cycles)]
    if len(values) == 1 and cycles > 1:
        return [values[0] for _ in range(cycles)]
    if len(values) != cycles:
        raise ValueError(f"schedule length {len(values)} does not match cycle count {cycles}")
    return list(values)


def resolve_cycle_selection(
    cycle_index: int,
    cycles: int,
    default_corpus_path: Path,
    default_index_version: str,
    corpus_schedule: Sequence[str] | None = None,
    index_schedule: Sequence[str] | None = None,
) -> CycleSelection:
    corpus_items = normalize_schedule(list(corpus_schedule or []), cycles, str(default_corpus_path))
    index_items = normalize_schedule(list(index_schedule or []), cycles, default_index_version)
    return CycleSelection(
        cycle_index=cycle_index,
        corpus_path=Path(corpus_items[cycle_index - 1]),
        index_version=index_items[cycle_index - 1],
    )


def schedule_payload(corpus_schedule: Iterable[str], index_schedule: Iterable[str]) -> dict:
    return {
        "corpus_schedule": list(corpus_schedule),
        "index_schedule": list(index_schedule),
    }


