from __future__ import annotations

from pathlib import Path
from typing import List

from app.config import TraceSelectConfig
from app.haystack_backend import HaystackBackend
from app.simple_rag import SimpleRAGBackend
from app.types import PipelineResult, TestCase


class PipelineWrapper:
    def __init__(
        self,
        docs_dir: Path,
        backend: str = "simple",
        index_path: Path | None = None,
        model_version: str = "local-generator-v1",
        config: TraceSelectConfig | None = None,
    ) -> None:
        self.docs_dir = docs_dir
        self.backend_name = backend
        self.index_path = index_path
        self.model_version = model_version
        self.config = config or TraceSelectConfig()

        if backend == "haystack":
            self.backend = HaystackBackend(docs_dir=docs_dir)
        else:
            self.backend = SimpleRAGBackend(docs_dir=docs_dir, index_path=index_path)

    def build_index(self) -> None:
        self.backend.build_index()
        if hasattr(self.backend, "index_path") and self.index_path:
            try:
                self.backend.save(self.index_path)
            except Exception:
                pass

    def run(self, test_case: TestCase, mode: str = "full", seed: int | None = None) -> PipelineResult:
        return self.backend.run(
            query=test_case.query,
            mode=mode,
            model_version=self.model_version,
            test_id=test_case.test_id,
            top_k=self.config.top_k_docs,
            seed=seed,
        )

    def sample_outputs(self, test_case: TestCase, k: int, mode: str = "full", seed: int | None = None) -> List[PipelineResult]:
        results = []
        for idx in range(k):
            local_seed = None if seed is None else seed + idx
            results.append(self.run(test_case=test_case, mode=mode, seed=local_seed))
        return results

    @property
    def index_version(self) -> str:
        return getattr(self.backend, "index_version", "unknown")



