"""Package the saved-data reconstruction without the earlier research archives."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def files_for_review():
    files = {
        "README.md", "PROVENANCE.md", "PROTOCOL.md", "experiment.json", "requirements.txt",
        "inputs/metropt3-windows.json", "outputs/freeze.json",
        "outputs/evaluation/decisions.jsonl", "outputs/evaluation/oracles.jsonl",
        "outputs/pilot_ingress/oracles.jsonl", "outputs/pilot_ingress/timing_estimates.json",
        "outputs/report/report.json", "review_revision/PROTOCOL.md", "review_revision/design.json",
        "vendor/saner/RIGHTS.md",
    }
    for pattern in (
        "src/*.py", "tests/*.py", "review_revision/*.py", "review_revision/outputs/**/*",
        "paper/tables/*.tex", "paper/figures/*.pdf", "scripts/*.py",
        "vendor/saner/study_b/source/app/*.py", "vendor/saner/study_b/source/trace_select/**/*.py",
    ):
        files.update(path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern)
                     if path.is_file() and "__pycache__" not in path.parts)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = files_for_review()
    with ZipFile(args.out, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        hashes = {}
        for name in files:
            data = (ROOT / name).read_bytes()
            hashes[name] = sha256(data).hexdigest()
            archive.writestr(name, data)
        archive.writestr("SHA256SUMS.json", json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {len(files)} review files to {args.out}")


if __name__ == "__main__":
    main()
