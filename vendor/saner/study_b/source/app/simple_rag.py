from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.citations import format_citation_block
from app.telemetry import estimate_profile, stochasticity_for_mode
from app.types import PipelineResult, RetrievedDoc
from app.utils import read_text_files, sentence_split, sha256_text, tokenize, stable_hash


@dataclass
class Chunk:
    chunk_id: str
    title: str
    content: str
    source: str


class SimpleRAGBackend:
    def __init__(self, docs_dir: Path, index_path: Path | None = None) -> None:
        self.docs_dir = docs_dir
        self.index_path = index_path
        self.vectorizer: TfidfVectorizer | None = None
        self.chunks: List[Chunk] = []
        self.matrix = None
        self.index_version = "uninitialized"

    def build_index(self) -> None:
        docs = read_text_files(self.docs_dir)
        chunks: List[Chunk] = []
        for title, text in docs.items():
            sentences = sentence_split(text)
            if not sentences:
                continue
            block: List[str] = []
            block_id = 0
            for sent in sentences:
                block.append(sent)
                if len(" ".join(block)) > 500:
                    chunk_text = " ".join(block)
                    chunks.append(Chunk(
                        chunk_id=f"{title}_{block_id}",
                        title=title,
                        content=chunk_text,
                        source=f"{title}.txt",
                    ))
                    block = []
                    block_id += 1
            if block:
                chunks.append(Chunk(
                    chunk_id=f"{title}_{block_id}",
                    title=title,
                    content=" ".join(block),
                    source=f"{title}.txt",
                ))

        if not chunks:
            raise ValueError(f"No usable documents found in {self.docs_dir}")

        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
        self.matrix = self.vectorizer.fit_transform([c.content for c in chunks])
        self.chunks = chunks
        self.index_version = stable_hash([c.chunk_id + c.content[:120] for c in chunks])

    def save(self, path: Path) -> None:
        if self.vectorizer is None or self.matrix is None:
            self.build_index()
        with path.open("wb") as handle:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "chunks": self.chunks,
                "index_version": self.index_version,
            }, handle)

    def load(self, path: Path) -> None:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        self.vectorizer = payload["vectorizer"]
        self.matrix = payload["matrix"]
        self.chunks = payload["chunks"]
        self.index_version = payload["index_version"]

    def ensure_loaded(self) -> None:
        if self.vectorizer is None or self.matrix is None:
            if self.index_path and self.index_path.exists():
                self.load(self.index_path)
            else:
                self.build_index()
                if self.index_path:
                    self.save(self.index_path)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        self.ensure_loaded()
        assert self.vectorizer is not None and self.matrix is not None
        query_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        indices = np.argsort(scores)[::-1][:top_k]
        docs: List[RetrievedDoc] = []
        for idx in indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            chunk = self.chunks[int(idx)]
            docs.append(RetrievedDoc(
                doc_id=chunk.chunk_id,
                title=chunk.title,
                content=chunk.content,
                score=score,
                source=chunk.source,
            ))
        return docs

    def compose_answer(self, query: str, docs: List[RetrievedDoc], mode: str, rng: random.Random) -> str:
        if not docs:
            return "I do not have enough evidence in the indexed documents to answer that confidently."

        query_tokens = set(tokenize(query))
        candidate_sentences: List[Tuple[str, float, str]] = []
        for doc in docs:
            for sentence in sentence_split(doc.content):
                overlap = len(query_tokens & set(tokenize(sentence)))
                candidate_sentences.append((sentence, overlap + doc.score, doc.title))

        if not candidate_sentences:
            return "I found relevant documents, but not enough sentence-level evidence to answer confidently."

        candidate_sentences.sort(key=lambda item: item[1], reverse=True)
        stoch = stochasticity_for_mode(mode)
        top_pool = candidate_sentences[: max(3, min(12, len(candidate_sentences)))]
        rng.shuffle(top_pool)
        selected = sorted(top_pool[: min(3, len(top_pool))], key=lambda item: item[1], reverse=True)

        templates = [
            "Based on the indexed documents, {body}",
            "The corpus indicates that {body}",
            "From the available evidence, {body}",
            "A concise answer is: {body}",
        ]
        body = " ".join(sentence for sentence, _, _ in selected)
        selected_docs = [doc for doc in docs if doc.title in {title for _, _, title in selected}] or docs[:3]
        should_cite = any(keyword in query.lower() for keyword in ["citation", "cite", "source"])
        if stoch > 0.5 and len(selected) > 1:
            sentences = [sentence for sentence, _, _ in selected]
            rng.shuffle(sentences)
            body = " ".join(sentences)

        answer = rng.choice(templates).format(body=body)
        citation_block = format_citation_block(selected_docs)
        if should_cite and citation_block:
            answer = f"{answer} {citation_block}"
        return answer

    def run(self, query: str, mode: str, model_version: str, test_id: str, top_k: int = 3, seed: int | None = None) -> PipelineResult:
        docs = self.retrieve(query=query, top_k=top_k)
        rng = random.Random(seed if seed is not None else random.randint(1, 10_000_000))
        answer = self.compose_answer(query=query, docs=docs, mode=mode, rng=rng)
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
            backend="simple",
            extra={
                "query_hash": sha256_text(query),
                "top_k": top_k,
            },
        )



