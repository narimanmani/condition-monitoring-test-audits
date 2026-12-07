from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
from functools import lru_cache
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List


WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return value or "item"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_hash(parts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()




def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(child).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


@lru_cache(maxsize=32)
def _load_corpus_overlay(folder_str: str) -> Dict[str, Any] | None:
    folder = Path(folder_str)
    manifest_path = folder / "corpus_overlay.json"
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_text_files(folder: Path) -> Dict[str, str]:
    docs: Dict[str, str] = {}
    overlay = _load_corpus_overlay(str(folder.resolve()))
    if overlay is not None:
        base_dir = overlay.get("base_corpus")
        if base_dir:
            docs.update(read_text_files((folder / base_dir).resolve()))
        for doc_id in overlay.get("remove_documents", []):
            docs.pop(str(doc_id), None)
    for path in sorted(folder.glob("*.txt")) + sorted(folder.glob("*.md")):
        docs[path.stem] = path.read_text(encoding="utf-8", errors="ignore")
    return docs


def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def keyword_counts(text: str, top_n: int = 15) -> List[str]:
    tokens = [tok for tok in tokenize(text) if len(tok) > 3]
    stop = {"this","that","with","from","have","which","their","these","those",
            "about","into","when","what","where","while","using","used","each",
            "food","foods","diet","health","nutrition","vitamin"}
    freq = Counter(tok for tok in tokens if tok not in stop)
    return [token for token, _ in freq.most_common(top_n)]


def sentence_split(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def random_choice_weighted(items: List[Any], weights: List[float], rng: random.Random) -> Any:
    total = sum(weights)
    if total <= 0:
        return rng.choice(items)
    threshold = rng.random() * total
    acc = 0.0
    for item, weight in zip(items, weights):
        acc += weight
        if acc >= threshold:
            return item
    return items[-1]


def mean(values: List[float]) -> float:
    return sum(values) / max(len(values), 1)


def variance(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def cosine_like_overlap(a: str, b: str) -> float:
    ta = Counter(tokenize(a))
    tb = Counter(tokenize(b))
    if not ta or not tb:
        return 0.0
    dot = sum(ta[t] * tb[t] for t in set(ta) & set(tb))
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)



