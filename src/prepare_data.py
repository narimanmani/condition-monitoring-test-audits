from __future__ import annotations

import argparse
import csv
import io
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from common import ROOT, digest, file_hash, read_json, write_json

CHANNELS = ("TP2", "TP3", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
SOURCE_URL = "https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip"
CSV_MEMBER = "MetroPT3(AirCompressor).csv"


def prepare(source: Path, destination: Path, config: dict) -> dict:
    bounds = {}
    for name, start in config["monitoring_window_dates"].items():
        incident = datetime.fromisoformat(start)
        control = incident - timedelta(days=config["control_days_before"])
        for kind, first in (("recorded", incident), ("comparison", control)):
            bounds[f"{name}/{kind}"] = (str(first), str(first + timedelta(hours=config["window_hours"])))
    snapshots = {name: [] for name in bounds}
    visited = 0
    with ZipFile(source).open(CSV_MEMBER) as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        if not set((*CHANNELS, "timestamp")).issubset(rows.fieldnames or ()):
            raise ValueError("MetroPT-3 columns do not match the frozen measurement plan")
        ranges = sorted((begin, end, name) for name, (begin, end) in bounds.items())
        timestamp_before = ""
        cursor = 0
        for row in rows:
            timestamp = row["timestamp"]
            if timestamp < timestamp_before:
                raise ValueError("Source timestamps are not ordered")
            timestamp_before = timestamp
            visited += 1
            while cursor < len(ranges) and timestamp >= ranges[cursor][1]:
                cursor += 1
            if cursor < len(ranges) and timestamp >= ranges[cursor][0]:
                values = [float(row[key]) for key in CHANNELS]
                if not all(isfinite(value) for value in values):
                    raise ValueError(f"Non-finite source reading at {timestamp}")
                snapshots[ranges[cursor][2]].append([timestamp, *values])
    report = {}
    for name, readings in snapshots.items():
        if len(readings) < 256:
            raise ValueError(f"Insufficient trace length for {name}: {len(readings)}")
        times = [datetime.fromisoformat(row[0]) for row in readings]
        gaps = [(second - first).total_seconds() for first, second in zip(times, times[1:])]
        report[name] = {
            "planned_range": bounds[name],
            "rows": len(readings),
            "first": readings[0][0],
            "last": readings[-1][0],
            "median_gap_seconds": median(gaps),
            "gaps_over_30_seconds": sum(gap > 30 for gap in gaps),
            "duplicate_timestamps": sum(gap == 0 for gap in gaps),
            "content_sha256": digest(readings),
        }
    result = {"source": SOURCE_URL, "dataset_doi": "10.24432/C5VW3R", "license": "CC BY 4.0",
              "archive_sha256": file_hash(source), "raw_rows_scanned": visited,
              "channels": list(CHANNELS), "inventory": report, "traces": snapshots}
    write_json(destination, result)
    print(f"Scanned {visited:,} readings. Prepared {len(snapshots)} replay windows.")
    for name, window in report.items():
        print(f"{name}: {window['rows']} readings ({window['first']} to {window['last']})")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract versioned replay fixtures from the official MetroPT-3 ZIP")
    parser.add_argument("--source", type=Path, default=ROOT / "inputs" / "metropt3.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "inputs" / "metropt3-windows.json")
    args = parser.parse_args()
    prepare(args.source, args.out, read_json(ROOT / "experiment.json"))


if __name__ == "__main__":
    main()
