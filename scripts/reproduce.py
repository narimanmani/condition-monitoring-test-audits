"""Rebuild the Sensors manuscript results from the versioned evidence."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ("metropt3.zip", "SANER2027_Anonymous_Reproducibility.zip")
SNAPSHOT_FOLDERS = ("inputs", "outputs", "review_revision", "scripts", "src", "tests", "vendor")
SNAPSHOT_FILES = ("PROTOCOL.md", "experiment.json", "requirements.txt")
GENERATED_REPORTS = (
    "outputs/saner_calibration_check.json",
    "outputs/report/verification.json",
    "outputs/report/RESULTS.md",
    "outputs/report/CASE_STUDY.md",
    "review_revision/outputs/archive_diagnosis.json",
    "review_revision/outputs/review_results.json",
    "review_revision/outputs/rq_feedback_diagnostics.json",
    "review_revision/outputs/wall_timing.csv",
)


def compare(actual: Path, reference: Path) -> None:
    if actual.read_bytes() != reference.read_bytes():
        raise RuntimeError(f"Rebuilt file differs from the archived version: {reference.relative_to(ROOT)}")


def reproduce(workspace: Path, artifacts: Path) -> None:
    for name in SNAPSHOT_FILES:
        shutil.copy2(ROOT / name, workspace / name)
    for name in SNAPSHOT_FOLDERS:
        shutil.copytree(
            ROOT / name,
            workspace / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    env = os.environ.copy()
    env.update(
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLCONFIGDIR=str(workspace / ".matplotlib"),
    )
    commands = (
        ("-m", "unittest", "discover", "-s", "tests", "-v"),
        ("-m", "unittest", "discover", "-s", "review_revision", "-p", "test_scheduler.py", "-v"),
        ("src/prepare_data.py",),
        ("src/run.py", "archive"),
        ("src/verify_results.py",),
        ("review_revision/analyze_archive.py",),
        ("review_revision/report_review.py",),
        ("review_revision/analyze_feedback.py",),
        ("review_revision/make_review_tables.py", "--out", str(artifacts / "tables")),
        ("scripts/make_alarm_figure.py", "--out", str(artifacts / "figures" / "alarm-replay.pdf")),
    )
    for command in commands:
        print("Running", " ".join(command), flush=True)
        subprocess.run([sys.executable, "-B", *command], cwd=workspace, env=env, check=True)

    compare(workspace / "inputs/metropt3-windows.json", ROOT / "inputs/metropt3-windows.json")
    for name in GENERATED_REPORTS:
        compare(workspace / name, ROOT / name)
        destination = artifacts / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(workspace / name, destination)

    archived_tables = {path.name: path for path in (ROOT / "paper/tables").glob("*.tex")}
    generated_tables = {path.name: path for path in (artifacts / "tables").glob("*.tex")}
    if not archived_tables or archived_tables.keys() != generated_tables.keys():
        raise RuntimeError("The rebuilt manuscript table set differs from the archived table set")
    for name, path in archived_tables.items():
        compare(generated_tables[name], path)
    print(f"Matched the frozen replay windows, {len(GENERATED_REPORTS)} reports, and all "
          f"{len(archived_tables)} manuscript tables. Rebuilt the alarm replay figure.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced", help="A new output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Use a new output directory: {out}")

    missing = [name for name in ARCHIVES if not (ROOT / "inputs" / name).is_file()]
    if missing:
        parser.error(f"Download these v1.0.0 release assets into inputs/ first: {', '.join(missing)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sensor-repro-", dir=out.parent) as directory:
        temporary = Path(directory)
        workspace = temporary / "workspace"
        workspace.mkdir()
        artifacts = temporary / "results"
        reproduce(workspace, artifacts)
        artifacts.rename(out)
    print(f"Reproduction output: {out}")


if __name__ == "__main__":
    main()
