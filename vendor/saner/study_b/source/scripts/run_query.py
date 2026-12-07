from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from app.config import TraceSelectConfig
from app.pipeline_wrapper import PipelineWrapper
from app.types import TestCase


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single query against the QA system.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--mode", choices=["full", "light", "cached"], default="full")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--index-path", type=Path, default=ROOT / "state" / "simple_index.pkl")
    parser.add_argument("--model-version", default="local-generator-v1")
    args = parser.parse_args()

    wrapper = PipelineWrapper(
        docs_dir=args.docs_dir,
        index_path=args.index_path,
        backend=args.backend,
        model_version=args.model_version,
        config=TraceSelectConfig(),
    )

    test_case = TestCase(
        test_id="adhoc",
        query=args.query,
        intent="fact_based_qa",
        risk=2,
        dependencies=["index", "llm"],
        oracle_type="semantic",
        expected_properties=[],
        metadata={},
    )

    result = wrapper.run(test_case=test_case, mode=args.mode)
    print("\nAnswer:\n")
    print(result.answer)
    print("\nRetrieved docs:\n")
    for doc in result.retrieved_docs:
        print(f"- {doc.title} ({doc.score:.3f}): {doc.short_content()}")


if __name__ == "__main__":
    main()


