from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.types import TestCase  # noqa: E402
from app.utils import ensure_dir, load_json, save_json, utc_timestamp  # noqa: E402


def load_tests(path: Path) -> List[TestCase]:
    payload = load_json(path, default=[])
    return [TestCase(**item) for item in payload]


def save_tests(path: Path, tests: List[TestCase]) -> None:
    save_json(path, [test.to_dict() for test in tests])


def results_run_dir(results_root: Path, prefix: str, run_id: str | None = None) -> Path:
    directory = ensure_dir(results_root / prefix / (run_id or utc_timestamp()))
    return directory


def dump_jsonl(path: Path, rows: List[dict]) -> None:
    ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


