from __future__ import annotations

import random
from pathlib import Path
from typing import List

from app.citations import format_citation_block
from app.telemetry import estimate_profile, stochasticity_for_mode
from app.types import PipelineResult, RetrievedDoc
from app.utils import read_text_files, sentence_split, sha256_text, stable_hash, tokenize


class HaystackBackend:
    '''
    Retrieval-only Haystack backend.

    This prototype uses Haystack for document storage and retrieval when
    `farm-haystack` is installed. Answer composition remains local so the
    system stays offline and reproducible.
    '''

    def __init__(self, docs_dir: Path) -> None:
        self.docs_dir = docs_dir
        self._document_store = None
        self._retriever = None
        self.index_version = "uninitialized"

    def build_index(self) -> None:
        try:
            from haystack import Document
            from haystack.document_stores import InMemoryDocumentStore
            from haystack.nodes import BM25Retriever
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Haystack backend requested but farm-haystack is not installed. "
                "Install `requirements-haystack.txt` or use `--backend simple`."
            ) from exc

        docs = read_text_files(self.docs_dir)
        try:
            store = InMemoryDocumentStore(use_bm25=True)
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Haystack backend requested but its inference dependencies are missing. "
                "Install `requirements-haystack.txt` (which includes `farm-haystack[inference]`) "
                "or use `--backend simple`."
            ) from exc
        haystack_docs = []
        for title, text in docs.items():
            blocks = sentence_split(text)
            if not blocks:
                continue
            joined = " ".join(blocks)
            haystack_docs.append(Document(content=joined, meta={"title": title, "source": f"{title}.txt"}))
        if not haystack_docs:
            raise ValueError(f"No usable documents found in {self.docs_dir}")

        store.write_documents(haystack_docs)
        retriever = BM25Retriever(document_store=store)
        self._document_store = store
        self._retriever = retriever
        self.index_version = stable_hash([doc.meta["title"] + doc.content[:120] for doc in haystack_docs])

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        if self._retriever is None:
            self.build_index()
        items = self._retriever.retrieve(query=query, top_k=top_k)
        docs: List[RetrievedDoc] = []
        for idx, item in enumerate(items):
            docs.append(RetrievedDoc(
                doc_id=f"{item.meta.get('title', 'doc')}_{idx}",
                title=item.meta.get("title", "document"),
                content=item.content,
                score=float(getattr(item, "score", 1.0) or 1.0),
                source=item.meta.get("source"),
            ))
        return docs

    def compose_answer(self, query: str, docs: List[RetrievedDoc], mode: str, seed: int | None = None) -> str:
        if not docs:
            return "I do not have enough evidence in the indexed documents to answer that confidently."
        rng = random.Random(seed if seed is not None else random.randint(1, 10_000_000))
        stoch = stochasticity_for_mode(mode)
        query_tokens = set(tokenize(query))
        candidate_sentences = []
        for doc in docs:
            for sentence in sentence_split(doc.content):
                overlap = len(query_tokens & set(tokenize(sentence)))
                candidate_sentences.append((sentence, overlap + doc.score, doc.title))
        candidate_sentences.sort(key=lambda item: item[1], reverse=True)
        chosen = candidate_sentences[: min(3, len(candidate_sentences))]
        if stoch > 0.5 and len(chosen) > 1:
            rng.shuffle(chosen)
        body = " ".join(sentence for sentence, _, _ in chosen)
        template = rng.choice([
            "Based on retrieved evidence, {body}",
            "The indexed corpus indicates that {body}",
            "A grounded answer is: {body}",
        ])
        answer = template.format(body=body)
        if any(keyword in query.lower() for keyword in ["citation", "cite", "source"]):
            citation_block = format_citation_block(docs[:3])
            if citation_block:
                answer = f"{answer} {citation_block}"
        return answer

    def run(self, query: str, mode: str, model_version: str, test_id: str, top_k: int = 3, seed: int | None = None) -> PipelineResult:
        docs = self.retrieve(query=query, top_k=top_k)
        answer = self.compose_answer(query=query, docs=docs, mode=mode, seed=seed)
        latency_ms, energy_wh, cost_usd = estimate_profile(mode=mode, answer_len=len(answer), doc_count=len(docs))
        return PipelineResult(
            test_id=test_id,
            query=query,
            answer=answer,
            retrieved_docs=docs,
            traces=["retrieve", "compose", "finalize"],
            model_version=model_version,
            index_version=self.index_version,
            latency_ms=latency_ms,
            energy_wh=energy_wh,
            cost_usd=cost_usd,
            mode=mode,
            backend="haystack",
            extra={"query_hash": sha256_text(query), "top_k": top_k},
        )



