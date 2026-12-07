from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from app.utils import keyword_counts, read_text_files, sha256_text, stable_hash
from trace_select.models import DependencyFingerprint


class Fingerprinter:
    """Builds lightweight dependency fingerprints from local canaries."""

    def __init__(self, docs_dir: Path) -> None:
        self.docs_dir = docs_dir

    def _doc_stats(self) -> Dict[str, object]:
        docs = read_text_files(self.docs_dir)
        lengths = [len(text.split()) for text in docs.values()] or [0]
        keywords = keyword_counts(" ".join(docs.values()), top_n=20)
        doc_hashes = {name: sha256_text(text) for name, text in docs.items()}
        return {
            "doc_count": len(docs),
            "lengths": lengths,
            "keywords": keywords,
            "hash": stable_hash([name + doc_hashes[name] for name in sorted(doc_hashes)]),
            "doc_hashes": doc_hashes,
            "doc_ids": sorted(doc_hashes),
        }

    def build_all(
        self,
        model_version: str,
        index_version: str = "",
        backend: str = "simple",
        retriever_config: Dict[str, object] | None = None,
    ) -> Dict[str, DependencyFingerprint]:
        stats = self._doc_stats()
        retriever_config = retriever_config or {}
        lengths: List[int] = stats["lengths"]
        mean_len = sum(lengths) / max(len(lengths), 1)
        var_len = sum((value - mean_len) ** 2 for value in lengths) / max(len(lengths) - 1, 1)
        rank_hist = [float(len(word)) for word in stats["keywords"][:10]]
        rank_hist += [0.0] * max(0, 10 - len(rank_hist))
        common_meta = {
            "doc_count": int(stats["doc_count"]),
            "doc_ids": list(stats["doc_ids"]),
            "doc_hashes": dict(stats["doc_hashes"]),
            "keyword_sample": list(stats["keywords"][:10]),
            "corpus_path": str(self.docs_dir),
            "corpus_hash": stats["hash"],
        }
        resolved_index_version = index_version or stats["hash"]
        return {
            "index": DependencyFingerprint(
                dependency_name="index",
                version_hash=stable_hash([stats["hash"], resolved_index_version]),
                embedding_mean=[float(stats["doc_count"]), float(mean_len)],
                embedding_cov_diag=[float(var_len), 0.0],
                ranking_distribution=rank_hist[:10],
                canary_count=int(stats["doc_count"]),
                metadata={**common_meta, "index_version": resolved_index_version},
            ),
            "llm": DependencyFingerprint(
                dependency_name="llm",
                version_hash=model_version,
                embedding_mean=[float(len(model_version))],
                embedding_cov_diag=[0.0],
                ranking_distribution=[float(ord(ch) % 10) for ch in model_version[:10]] + [0.0] * max(0, 10 - len(model_version[:10])),
                canary_count=max(len(model_version), 1),
                metadata={"model_version": model_version},
            ),
            "retriever": DependencyFingerprint(
                dependency_name="retriever",
                version_hash=stable_hash([stats["hash"], model_version, resolved_index_version, backend, str(sorted(retriever_config.items())), "retriever"]),
                embedding_mean=[float(mean_len), float(len(stats["keywords"]))],
                embedding_cov_diag=[float(var_len), float(len(stats["keywords"]) / 10.0)],
                ranking_distribution=rank_hist[:10],
                canary_count=int(stats["doc_count"]),
                metadata={**common_meta, "backend_hint": backend, "retriever_config": retriever_config, "index_version": resolved_index_version},
            ),
        }


