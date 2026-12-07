"""Regression checks for the new scheduling behaviors."""

import random
import unittest

from revision_data import test_catalogs, inputs
from scheduler import BY_NAME, Execution, History, Plan, audit_draws, execute, model_oracle
from common import ChangeView


class RevisionSchedulerTests(unittest.TestCase):
    def test_reclaim_preserves_deadline_without_repeating_tests(self):
        cost = dict.fromkeys(("a", "b", "c", "d"), 2)
        plan = Plan(("a",), ("b",), (1.0,), ("a", "b", "c", "d"), ("a",), ("b",),
                    "base", 0.0, 3, 1, 1, 0, 0)
        records, elapsed = execute(plan, BY_NAME["reclaim_focused"], cost, 7, lambda _: True, modeled=True)
        self.assertEqual([(r.name, r.stage) for r in records], [
            ("a", "primary"), ("b", "audit"), ("c", "continuation"),
        ])
        self.assertEqual(elapsed, 6)
        self.assertTrue(all(r.in_time for r in records))

    def test_zero_focus_uses_uniform_sampling_and_one_focus_uses_disagreement(self):
        costs = dict.fromkeys(("a", "b", "c"), 2)
        draw, probability = audit_draws(list(costs), {"b"}, costs, 2, 1.0, 1, random.Random(4))
        self.assertEqual((draw, probability), (("b",), (1.0,)))
        uniform = audit_draws(list(costs), {"b"}, costs, 2, 0.0, 1, random.Random(4))
        fallback = audit_draws(list(costs), set(), costs, 2, 1.0, 1, random.Random(4))
        self.assertEqual(uniform, fallback)
        self.assertAlmostEqual(uniform[1][0], 1 / 3)

    def test_late_verdict_does_not_enter_history(self):
        view = ChangeView("case", "monitoring", "contract", 1, ("ruleaa",), "g0")
        history = History()
        history.observe(view, [Execution("ruleaa-0", "audit", True, False, 7, 7)])
        self.assertEqual(history.predict("contract", "ruleaa-0", .25), .25)
        self.assertFalse(history.last_failure)

    def test_oracle_buys_one_test_per_rule(self):
        _, _, data, _ = inputs()
        specs = {test.name: test for test in test_catalogs(data)["monitoring"]}
        costs = {"ruleaa-0": 2, "ruleaa-1": 4, "ruleab-1": 3}
        self.assertEqual(model_oracle(set(costs), specs, costs, 5), 2)
        self.assertEqual(model_oracle(set(costs), specs, costs, 4), 1)


if __name__ == "__main__":
    unittest.main()
