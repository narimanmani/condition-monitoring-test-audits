from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from pathlib import Path
from statistics import quantiles
from time import perf_counter_ns

from common import ChangeView, Item, Scenario, TestSpec, Verdict, seed
from app.simple_rag import SimpleRAGBackend


def document_items() -> list[Item]:
    return [Item(f"asset{chr(97 + group)}{chr(97 + column)}", f"g{group}", f"reference asset {group}")
            for group in range(6) for column in range(6)]


def monitoring_items(channels: list[str]) -> list[Item]:
    return [Item(f"rule{chr(97 + channel)}{chr(97 + rule)}", f"g{channel}", f"{name} alarm {rule + 1}")
            for channel, name in enumerate(channels) for rule in range(3)]


def catalog(items: list[Item], monitor: bool) -> list[TestSpec]:
    return [TestSpec(f"{item.key}-{variant}", item.key, item.group, variant, item.label)
            for item in items for variant in range(2 if monitor else 1)]


def _doc_value(item: Item, scenario: Scenario | None) -> str:
    if scenario is None or item.key not in scenario.affected:
        return f"original{item.key}"
    return f"revision{chr(97 + scenario.view.index % 26)}{item.key}"


def _source_document(item: Item, token: str | None) -> str:
    return f"The approved register for {item.key} {item.label} records {'unavailable' if token is None else token}."


class DocumentFixture:
    """Executes the archived TF-IDF application on new requirement artifacts."""

    def __init__(self, scenario: Scenario, items: list[Item], location: Path) -> None:
        self.view = scenario.view
        self.specs = catalog(items, monitor=False)
        self.expected = {item.key: _doc_value(item, scenario) for item in items}
        self.baseline = {item.key: _doc_value(item, None) for item in items}
        self.apps = {}
        self.phrases = ("approved register", "verified reference code", "current register value")
        self.setup_ns = 0
        for version in ("reference", "changed"):
            directory = location / version
            directory.mkdir()
            for index, item in enumerate(items):
                value = self.expected[item.key]
                if version == "changed" and item.key in scenario.seeded:
                    if self.view.route == "corpus":
                        value = self.baseline[item.key]
                    elif self.view.route == "contract":
                        value = self.expected[items[(index + 1) % len(items)].key]
                    else:
                        value = None
                (directory / f"key_{item.key}.txt").write_text(_source_document(item, value), encoding="utf-8")
            start = perf_counter_ns()
            backend = SimpleRAGBackend(directory)
            backend.build_index()
            self.setup_ns += perf_counter_ns() - start
            self.apps[version] = backend
        self.rules = {"intended_tokens": self.expected, "previous_tokens": self.baseline}

    def run(self, spec: TestSpec, reference: bool = False) -> Verdict:
        backend = self.apps["reference" if reference else "changed"]
        count = 1 + (ord(spec.item[-1]) - ord("a")) % len(self.phrases)
        answers = []
        for phrase in self.phrases[:count]:
            result = backend.run(f"What is the {phrase} for {spec.item}?",
                                 "full", "saner-tfidf", spec.name, top_k=1,
                                 seed=seed("answer", self.view.case, spec.name, phrase))
            answers.append(result.answer)
        expected = self.expected[spec.item]
        passes = [expected in re.findall(r"[a-z]+", answer.lower()) for answer in answers]
        return Verdict(not all(passes), {"required_token": expected}, {"answers": answers, "passes": passes})


@dataclass(frozen=True)
class AlarmRule:
    field: str
    multiplier: float
    threshold: float
    high: bool
    dwell: int


def _observed_alarm(rule: AlarmRule, messages: list[str]) -> dict:
    alarms, run, checksum = [], 0, 0.0
    for message in messages:
        packet = json.loads(message)
        value = packet["readings"][rule.field] * rule.multiplier
        checksum += value
        matches = value >= rule.threshold if rule.high else value <= rule.threshold
        run = run + 1 if matches else 0
        if run == rule.dwell:
            alarms.append(packet["timestamp"])
    return {"alarms": alarms, "normalized_sum": round(checksum, 7), "samples": len(messages)}


def _specified_alarm(rule: AlarmRule, rows: list[list], position: dict[str, int]) -> dict:
    # Independent expression of the intended rule as contiguous runs.
    values = [float(row[position[rule.field]]) * rule.multiplier for row in rows]
    matches = [value >= rule.threshold if rule.high else value <= rule.threshold for value in values]
    alarms = []
    offset = 0
    for passing, block in groupby(matches):
        length = sum(1 for _ in block)
        if passing and length >= rule.dwell:
            alarms.append(rows[offset + rule.dwell - 1][0])
        offset += length
    return {"alarms": alarms, "normalized_sum": round(sum(values), 7), "samples": len(rows)}


class AlarmFixture:
    """An authored, offline software workflow over recorded telemetry."""

    def __init__(self, scenario: Scenario, items: list[Item], data: dict) -> None:
        self.view = scenario.view
        self.specs = catalog(items, monitor=True)
        start = perf_counter_ns()
        self.positions = {name: i for i, name in enumerate(data["channels"], start=1)}
        self.rules = {}
        self.applied = {}
        pilot = data["traces"]["april/recorded"]
        for i, item in enumerate(items):
            name = data["channels"][i // 3]
            # The empirical thresholds are set solely from the development window.
            thresholds = quantiles([row[self.positions[name]] for row in pilot], n=10)
            threshold = thresholds[2 + (i % 3) * 2]
            intended = AlarmRule(name, 1.0, threshold, i % 3 != 0, 2 + i % 3)
            if item.key in scenario.affected:
                if self.view.route == "contract":
                    intended = replace(intended, high=not intended.high)
                elif self.view.route == "corpus":
                    intended = replace(intended, multiplier=1.1, threshold=threshold * 1.1)
                else:
                    intended = replace(intended, dwell=1 + i % 3)
            applied = intended
            if item.key in scenario.seeded:
                if self.view.route == "contract":
                    applied = replace(intended, field=data["channels"][(i // 3 + 1) % len(data["channels"])])
                elif self.view.route == "corpus":
                    applied = replace(intended, multiplier=1.0)
                else:
                    applied = replace(intended, dwell=intended.dwell + 2)
            self.rules[item.key] = intended
            self.applied[item.key] = applied

        self.segments = {}
        self.packets = {}
        self.expected = {}
        channels = data["channels"]
        encoded = {}
        for kind in ("recorded", "comparison"):
            encoded[kind] = [json.dumps({"timestamp": row[0], "readings": dict(zip(channels, row[1:], strict=True))})
                             for row in data["traces"][f"{scenario.window}/{kind}"]]
        for i, spec in enumerate(self.specs):
            kind = "comparison" if spec.variant else "recorded"
            trace = data["traces"][f"{scenario.window}/{kind}"]
            length = min(len(trace), (360, 700, 1050)[(i // 2) % 3])
            span = len(trace) - length + 1
            start_row = (i * 23 + self.view.index * 7) % span
            samples = trace[start_row:start_row + length]
            self.segments[spec.name] = samples
            self.packets[spec.name] = encoded[kind][start_row:start_row + length]
            self.expected[spec.name] = _specified_alarm(self.rules[spec.item], samples, self.positions)
        self.setup_ns = perf_counter_ns() - start

    def run(self, spec: TestSpec, reference: bool = False) -> Verdict:
        rule = self.rules[spec.item] if reference else self.applied[spec.item]
        samples = self.segments[spec.name]
        expected = self.expected[spec.name]
        observed = _observed_alarm(rule, self.packets[spec.name])
        # Sum corroborates field/unit behavior and the time sequence validates alarms.
        violated = (observed["alarms"] != expected["alarms"] or
                    abs(observed["normalized_sum"] - expected["normalized_sum"]) > 1e-5)
        return Verdict(violated, {**expected, "rule": asdict(self.rules[spec.item])},
                       {**observed, "rule": asdict(rule), "first_sample": samples[0][0]})
