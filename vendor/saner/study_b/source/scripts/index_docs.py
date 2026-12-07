from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from app.config import TraceSelectConfig
from app.pipeline_wrapper import PipelineWrapper


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or refresh the document index.")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--index-path", type=Path, default=ROOT / "state" / "simple_index.pkl")
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--model-version", default="local-generator-v1")
    args = parser.parse_args()

    wrapper = PipelineWrapper(
        docs_dir=args.docs_dir,
        index_path=args.index_path,
        backend=args.backend,
        model_version=args.model_version,
        config=TraceSelectConfig(),
    )
    wrapper.build_index()
    print(f"Built {args.backend} index: {wrapper.index_version}")


if __name__ == "__main__":
    main()


