from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from app.utils import ensure_dir, load_json, save_json, sha256_directory, sha256_file, stable_hash, utc_timestamp


def git_commit_hash(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def configuration_slug(disable_cdm: bool = False, disable_rpe: bool = False, disable_ras: bool = False) -> str:
    if not disable_cdm and not disable_rpe and not disable_ras:
        return "full_trace_select"
    if disable_cdm and not disable_rpe and not disable_ras:
        return "ablation_no_cdm"
    if disable_rpe and not disable_cdm and not disable_ras:
        return "ablation_no_rpe"
    if disable_ras and not disable_cdm and not disable_rpe:
        return "ablation_no_ras"
    parts = ["custom"]
    if disable_cdm:
        parts.append("no_cdm")
    if disable_rpe:
        parts.append("no_rpe")
    if disable_ras:
        parts.append("no_ras")
    return "_".join(parts)


def default_run_id(run_label: str, seed: int, cycle_index: int | None = None) -> str:
    base = f"{run_label}_seed{seed:02d}"
    if cycle_index is not None:
        base += f"_cycle{cycle_index:02d}"
    return base


def resolve_run_dir(results_root: Path, configuration: str, run_id: str) -> Path:
    return ensure_dir(results_root / configuration / run_id)


def create_snapshot(
    snapshot_root: Path,
    docs_dir: Path,
    catalog_path: Path,
    model_version: str,
    backend: str,
    snapshot_label: str | None = None,
) -> Path:
    docs_hash = sha256_directory(docs_dir)
    catalog_hash = sha256_file(catalog_path)
    snapshot_id = snapshot_label or stable_hash([backend, model_version, docs_hash, catalog_hash])[:16]
    target = snapshot_root / snapshot_id
    docs_target = target / "docs"
    catalog_target = target / "test_catalog.json"
    manifest_path = target / "snapshot_manifest.json"
    ensure_dir(target)

    if not docs_target.exists():
        shutil.copytree(docs_dir, docs_target)
    if not catalog_target.exists():
        shutil.copy2(catalog_path, catalog_target)

    manifest = {
        "snapshot_id": snapshot_id,
        "backend": backend,
        "model_version": model_version,
        "docs_hash": docs_hash,
        "catalog_hash": catalog_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "docs_dir": str(docs_target),
        "catalog_path": str(catalog_target),
    }
    save_json(manifest_path, manifest)
    return target


def load_snapshot(snapshot_dir: Path | None) -> Dict[str, Any] | None:
    if snapshot_dir is None:
        return None
    manifest = load_json(snapshot_dir / "snapshot_manifest.json", default=None)
    if manifest is None:
        raise FileNotFoundError(f"Missing snapshot manifest in {snapshot_dir}")
    return manifest


def build_run_manifest(
    root: Path,
    run_label: str,
    run_id: str,
    configuration: str,
    configuration_flags: Dict[str, Any],
    backend: str,
    model_version: str,
    docs_version: str,
    index_version: str,
    test_catalog_hash: str,
    seed: int,
    experiment_mode: str,
    snapshot_manifest: Dict[str, Any] | None,
) -> Dict[str, Any]:
    return {
        "run_label": run_label,
        "run_id": run_id,
        "configuration": configuration,
        "configuration_flags": configuration_flags,
        "git_commit_hash": git_commit_hash(root),
        "backend": backend,
        "model_version": model_version,
        "docs_version": docs_version,
        "index_version": index_version,
        "test_catalog_hash": test_catalog_hash,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "timestamp_compact": utc_timestamp(),
        "random_seed": seed,
        "experiment_mode": experiment_mode,
        "snapshot": snapshot_manifest,
    }


