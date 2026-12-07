from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import ChangeView, Item, TestSpec as Spec, Verdict, make_sequence
from policies import Decision, History, decide, execute, greedy_rank, pack
from subjects import AlarmRule, _observed_alarm, _specified_alarm


class DesignTests(unittest.TestCase):
    def test_schedule_has_no_truth_in_selector_view(self):
        items = [Item(f"rule{i}", f"g{i // 4}", "") for i in range(24)]
        first = make_sequence(items, "document", 123, 12, "pilot")
        second = make_sequence(items, "document", 991, 12, "evaluation")
        self.assertEqual(first, make_sequence(items, "document", 123, 12, "pilot"))
        self.assertTrue({sc.view.case for sc in first}.isdisjoint(sc.view.case for sc in second))
        for sc in first + second:
            self.assertTrue(set(sc.seeded).issubset(sc.affected))
            self.assertFalse(hasattr(sc.view, "seeded"))
            self.assertFalse(hasattr(sc.view, "affected"))
            if sc.view.index % 5 == 0:
                self.assertEqual(sc.seeded, ())

    def test_time_packing_never_uses_excess_capacity(self):
        self.assertEqual(pack(["a", "b", "c", "d"], {"a": 3, "b": 9, "c": 2, "d": 1}, 5), ["a", "c"])

    def test_artifact_greedy_prioritizes_fresh_coverage(self):
        specs = [Spec("a", "ref1", "g0", 0, ""), Spec("b", "ref1", "g0", 1, ""),
                 Spec("c", "ref2", "g0", 0, ""), Spec("d", "ref3", "g2", 0, "")]
        view = ChangeView("fixture", "document", "contract", 1, ("ref1", "ref2"), "g0")
        self.assertEqual(greedy_rank(view, specs, {"a": 2, "b": 4, "c": 3, "d": 1})[:2], ["a", "c"])

    def test_focused_draw_retains_probability_for_other_skipped_tests(self):
        specs = [Spec(name, name, "g0", 0, "") for name in ("a", "b", "c", "d", "e")]
        view = ChangeView("fixture", "document", "contract", 1, ("a",), "g0")
        config = {"audit_time_fraction": 0.2, "focused_draw_weight": 0.8, "base_action_margin": 0.025}
        with patch("policies.archived_rank", return_value=(["a", "b", "c", "d", "e"], ["a"])), \
             patch("policies.greedy_rank", return_value=["d", "b", "a", "c", "e"]), \
             patch("policies.perf_counter_ns", return_value=0):
            focused = decide("focused_audit", view, specs, dict.fromkeys("abcde", 20),
                             History(), 80, config, 0, False)
            uniform = decide("uniform_audit", view, specs, dict.fromkeys("abcde", 20),
                             History(), 80, config, 0, False)
        # Raise the audit allocation so a 20-ns test can be scheduled.
        self.assertIsNone(focused.audit)
        self.assertIsNone(uniform.audit)
        config["audit_time_fraction"] = 0.25
        with patch("policies.archived_rank", return_value=(["a", "b", "c", "d", "e"], ["a"])), \
             patch("policies.greedy_rank", return_value=["d", "b", "a", "c", "e"]), \
             patch("policies.perf_counter_ns", return_value=0):
            focused = decide("focused_audit", view, specs, dict.fromkeys("abcde", 20),
                             History(), 80, config, 0, False)
            uniform = decide("uniform_audit", view, specs, dict.fromkeys("abcde", 20),
                             History(), 80, config, 0, False)
        self.assertEqual(focused.primary, ["a", "b", "c"])
        self.assertEqual(focused.focus_pool_size, 1)
        self.assertAlmostEqual(focused.audit_draw_probability, .9 if focused.audit == "d" else .1)
        self.assertAlmostEqual(uniform.audit_draw_probability, .5)

    def test_audit_over_allocation_is_withheld(self):
        primary = Spec("x", "x", "g0", 0, "")
        audit = Spec("y", "y", "g0", 0, "")
        decision = Decision(["x"], ["x"], ["y"], "y", 1, 1, 1.0, ["x"], "focused_audit",
                            "base", 0.0, 0, None, False, 20, 10, 2)
        elapsed = 0

        def run(spec):
            nonlocal elapsed
            elapsed += 10 if spec.name == "x" else 21
            return Verdict(True, {}, {})

        with patch("policies.perf_counter_ns", side_effect=lambda: elapsed):
            execution = execute(decision, {"x": primary, "y": audit}, run, 100, {"x": 10, "y": 10})
        self.assertTrue(execution["executed"][0]["in_time"])
        self.assertFalse(execution["executed"][1]["in_time"])
        history = History()
        history.update(ChangeView("fixture", "monitoring", "policy", 1, ("x",), "g0"), execution)
        self.assertEqual(history.observed, 1)
        self.assertEqual(history.total["y"], 0)
        self.assertEqual(history.faults["x"], 1)

    def test_alarm_reference_and_runtime_use_independent_inputs(self):
        rows = [["t0", 9.1, .02], ["t1", 9.5, .02], ["t2", 8.1, .08], ["t3", 8.3, .05]]
        payloads = [json.dumps({"timestamp": row[0], "readings": {"TP3": row[1], "TP2": row[2]}})
                    for row in rows]
        rule = AlarmRule("TP3", 1.0, 9.0, True, 2)
        expected = _specified_alarm(rule, rows, {"TP3": 1, "TP2": 2})
        actual = _observed_alarm(rule, payloads)
        incorrect = _observed_alarm(AlarmRule("TP2", 1.0, 9.0, True, 2), payloads)
        self.assertEqual(expected, actual)
        self.assertEqual(actual["alarms"], ["t1"])
        self.assertEqual(incorrect["alarms"], [])


if __name__ == "__main__":
    unittest.main()
