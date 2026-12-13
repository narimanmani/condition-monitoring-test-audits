"""Execute real tests with cooperative cutoff checks and timed stage returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from time import perf_counter_ns

from common import Verdict, seed
from prioritization import make_plan
from subjects import _observed_alarm


class StopAtDeadline(Exception):
    pass


@dataclass
class Clock:
    start: int
    budget: int
    guard: int
    enabled: bool = True
    observed: int | None = None

    @property
    def admission_limit(self):
        return self.budget - self.guard

    def check(self):
        if self.enabled:
            now = perf_counter_ns()
            if now - self.start >= self.admission_limit:
                self.observed = now
                raise StopAtDeadline


class CheckedPackets:
    def __init__(self, packets, clock, rows_per_check):
        self.packets = packets
        self.clock = clock
        self.rows_per_check = rows_per_check

    def __len__(self):
        return len(self.packets)

    def __iter__(self):
        for index, message in enumerate(self.packets):
            if index % self.rows_per_check == 0:
                self.clock.check()
            yield message


def run_test(app, spec, clock, rows_per_check, reference=False):
    """The original verdict rules, with cancellation between bounded units of work."""
    if not clock.enabled:
        return app.run(spec, reference=reference)
    if hasattr(app, "packets"):
        rule = app.rules[spec.item] if reference else app.applied[spec.item]
        packets = CheckedPackets(app.packets[spec.name], clock, rows_per_check)
        expected = app.expected[spec.name]
        observed = _observed_alarm(rule, packets)
        failed = (observed["alarms"] != expected["alarms"] or
                  abs(observed["normalized_sum"] - expected["normalized_sum"]) > 1e-5)
        return Verdict(failed, {**expected, "rule": asdict(app.rules[spec.item])},
                       {**observed, "rule": asdict(rule), "first_sample": app.segments[spec.name][0][0]})

    backend = app.apps["reference" if reference else "changed"]
    count = 1 + (ord(spec.item[-1]) - ord("a")) % len(app.phrases)
    answers = []
    for phrase in app.phrases[:count]:
        clock.check()
        result = backend.run(f"What is the {phrase} for {spec.item}?", "full", "saner-tfidf",
                             spec.name, top_k=1, seed=seed("answer", app.view.case, spec.name, phrase))
        answers.append(result.answer)
    expected = app.expected[spec.item]
    passes = [expected in re.findall(r"[a-z]+", answer.lower()) for answer in answers]
    return Verdict(not all(passes), {"required_token": expected}, {"answers": answers, "passes": passes})


@dataclass(frozen=True)
class Observation:
    name: str
    stage: str
    failed: bool
    in_time: bool
    in_phase: bool
    duration_ns: int
    finish_ns: int


def evaluate_stage(policy, learner, app, specs, costs, ranking_costs, clock, design, checkpoint, rng):
    plan = None
    actions = {}
    observations = []
    attempted = set()
    stopped_during = None
    unfinished_test = None
    phase = "planning"
    current = None
    before = sum(learner.scores.seen.values())
    try:
        clock.check()
        plan, actions = make_plan(policy, app.view, app.specs, costs, ranking_costs, learner,
                                  clock, design, checkpoint, rng)
        for phase, names in (("primary", plan.primary), ("audit", plan.audit),
                             ("continuation", plan.continuation)):
            phase_end = clock.budget
            if phase == "primary":
                phase_end -= plan.reserve_ns
            elif phase == "audit":
                phase_end = min(phase_end, perf_counter_ns() - clock.start + plan.reserve_ns)
            for name in names:
                if name in attempted:
                    continue
                clock.check()
                test_start = perf_counter_ns()
                if test_start - clock.start + costs[name] > min(phase_end, clock.admission_limit):
                    continue
                attempted.add(name)
                current = name
                verdict = run_test(app, specs[name], clock, design["alarm_cancel_chunk_rows"])
                finish = perf_counter_ns()
                current = None
                elapsed = finish - clock.start
                observations.append(Observation(name, phase, verdict.failed, elapsed <= clock.budget,
                                                elapsed <= phase_end, finish - test_start, elapsed))
    except StopAtDeadline:
        stopped_during = phase
        unfinished_test = current

    eligible = [result for result in observations
                if result.in_time and (policy.feedback == "overall" or result.in_phase)]
    updates = [] if checkpoint else eligible
    if not checkpoint:
        learner.scores.observe(app.view, updates)
        if actions:
            learner.tableau.observe(app.view.index, actions, {result.name: result.failed for result in updates})
    return {
        "plan": plan, "executed": observations, "stopped_during": stopped_during,
        "unfinished_test": unfinished_test, "history_before": before,
        "history_updates": [obs.name for obs in updates],
        "history_after": sum(learner.scores.seen.values()),
    }
