from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from trace_select.case_studies import write_generated_case_study_catalogs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic catalogs for the multi-domain case studies.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "testsuite" / "case_studies")
    args = parser.parse_args()

    written = write_generated_case_study_catalogs(args.output_dir)
    for case_study_id, path in written.items():
        print(f"[OK] {case_study_id}: {path}")


if __name__ == "__main__":
    main()


