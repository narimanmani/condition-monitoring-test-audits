from __future__ import annotations

import re
from typing import Iterable, List, Set

from app.types import PipelineResult, RetrievedDoc

CITATION_SPLIT_RE = re.compile(r"\s*;\s*|\s*,\s*(?=\[)")
DOC_ID_RE = re.compile(r"\[(?P<doc_id>[^\]]+)\]")


def normalize_citation_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def format_citation_block(docs: Iterable[RetrievedDoc], limit: int = 3) -> str:
    entries: List[str] = []
    seen: Set[str] = set()
    for doc in docs:
        key = normalize_citation_label(doc.doc_id or doc.title)
        if not key or key in seen:
            continue
        seen.add(key)
        title = doc.title.strip()
        source = (doc.source or "").strip()
        rendered = f"[{doc.doc_id}] {title}"
        if source:
            rendered += f" ({source})"
        entries.append(rendered)
        if len(entries) >= limit:
            break
    if not entries:
        return ""
    return "Sources: " + "; ".join(entries) + "."


def extract_citations(answer: str) -> List[str]:
    marker = "sources:"
    lower = answer.lower()
    if marker not in lower:
        return []
    start = lower.index(marker) + len(marker)
    citation_text = answer[start:].strip()
    citation_text = citation_text.split("\n", 1)[0].strip()
    citation_text = citation_text.rstrip(".")
    if not citation_text:
        return []
    parts = [part.strip() for part in CITATION_SPLIT_RE.split(citation_text) if part.strip()]
    parsed: List[str] = []
    for part in parts:
        doc_match = DOC_ID_RE.search(part)
        if doc_match:
            parsed.append(normalize_citation_label(doc_match.group("doc_id")))
            continue
        parsed.append(normalize_citation_label(part))
    return [item for item in parsed if item]


def retrieved_doc_labels(result: PipelineResult) -> Set[str]:
    labels: Set[str] = set()
    for doc in result.retrieved_docs:
        for candidate in [doc.doc_id, doc.title, doc.source or ""]:
            normalized = normalize_citation_label(candidate)
            if normalized:
                labels.add(normalized)
    return labels


def grounded_citation_labels(result: PipelineResult) -> Set[str]:
    cited = set(extract_citations(result.answer))
    if not cited:
        return set()
    grounded = retrieved_doc_labels(result)
    return {label for label in cited if label in grounded}


def has_grounded_citations(result: PipelineResult) -> bool:
    return bool(grounded_citation_labels(result))



