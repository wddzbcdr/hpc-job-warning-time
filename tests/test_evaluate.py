import itertools
import unittest

from warningtime import Job, Loss, Policy, Warning, evaluate


def single(times, *, policy=Policy(3), start=0, duration=60, loss=7200, end=8000, label=None):
    return evaluate(
        [Job("j", start, end, ("a", "b"), 2, duration)],
        [Loss("j", "x", loss, label)],
        [Warning(t, u) for t, u in times], policy,
    )


class Timing(unittest.TestCase):
    def test_window_has_two_closed_edges(self):
        for t, expected in [(1799, 0), (1800, 1), (6300, 1), (6301, 0)]:
            with self.subTest(t=t):
                stats = single([(t, "b")])["incidents"]
                self.assertEqual(stats["warned"], expected)
                self.assertAlmostEqual(stats["expected_uniform"], expected * 2 / 3)

    def test_must_have_started(self):
        self.assertEqual(single([(3000, "a")], start=3001)["incidents"]["warned"], 0)
        self.assertEqual(single([(3000, "a")], start=3000)["incidents"]["warned"], 1)

    def test_late_label_gives_negative_lead(self):
        row = single([], label=8700)["interrupted_jobs"][0]["clocks"]
        self.assertEqual(row["label"]["effective_lead_s"], -600)
        self.assertFalse(row["label"]["can_finish"])
        self.assertTrue(row["loss"]["can_finish"])

    def test_missing_label_is_not_a_negative(self):
        result = single([])
        self.assertNotIn("label", result["interrupted_jobs"][0]["clocks"])
        self.assertEqual(result["nominal_warning"]["label"], {"eligible": 0, "can_finish": 0})

    def test_early_end_and_start_after_loss(self):
        self.assertEqual(single([(6000, "a")], end=6000)["incidents"]["warned"], 0)
        result = single([(7400, "a")], start=7300)
        self.assertEqual(result["checkpoints"]["extra_writes"], 0)
        self.assertEqual(result["nominal_warning"]["loss"]["can_finish"], 0)

    def test_quiet_periods_anchor_at_first_emission(self):
        result = single([(3600, "a"), (1, "a"), (0, "a"), (3599, "b")])
        self.assertEqual(result["warnings"], {"raw": 4, "emitted": 3, "notifications": 2})
        self.assertEqual(result["checkpoints"]["extra_writes"], 2)
        self.assertEqual(result["incidents"]["warned"], 1)

    def test_other_unit_can_be_timely_while_write_is_suppressed(self):
        r = single([(1000, "a"), (2000, "b")])
        self.assertEqual(r["incidents"]["warned"], 1)
        self.assertEqual(r["checkpoints"]["extra_writes"], 1)
        self.assertEqual(r["checkpoints"]["saved_node_seconds"], 2000)

    def test_different_nominal_lead_leaves_the_observed_test_intact(self):
        r = single([(6000, "a")], policy=Policy(3, nominal_lead_s=30))
        self.assertEqual(r["incidents"]["warned"], 1)
        self.assertFalse(r["interrupted_jobs"][0]["clocks"]["loss"]["can_finish"])


class Incidents(unittest.TestCase):
    def test_joint_probability_matches_enumeration(self):
        # For incident x, the eligible sets change from {a,b} to {a,b,c}
        # to {b,c}. The second incident shares an eligible warning time.
        jobs = [Job("1", 0, 8000, ("a", "b"), 2, 60),
                Job("2", 0, 10000, ("b", "c"), 2, 60),
                Job("3", 0, 8000, ("d",), 1, 60)]
        losses = [Loss("1", "x", 7200), Loss("2", "x", 9000), Loss("3", "y", 7200)]
        warnings = [Warning(1800, "a"), Warning(4500, "b"), Warning(8100, "c")]
        result = evaluate(jobs, losses, warnings, Policy(4))
        self.assertEqual(result["incidents"]["warned"], 1)
        self.assertEqual(result["incidents"]["total"], 2)
        hits = []
        for first, second, third in itertools.product("abcd", repeat=3):
            x = first in "ab" or second in "abc" or third in "bc"
            y = first == "d" or second == "d"
            hits.append(int(x) + int(y))
        self.assertAlmostEqual(result["incidents"]["expected_uniform"], sum(hits) / len(hits))

    def test_multiple_warnings_at_one_time(self):
        r = single([(3600, "a"), (3600, "b")])
        self.assertAlmostEqual(r["incidents"]["expected_uniform"], 1 - (1 / 3)**2)
        self.assertEqual(r["checkpoints"]["extra_writes"], 1)

    def test_full_coverage(self):
        result = single([(6000, "b")], policy=Policy(2))
        self.assertEqual(result["incidents"]["expected_uniform"], 1.0)

    def test_empty_warning_series(self):
        r = single([])
        self.assertEqual(r["incidents"], {"total": 1, "warned": 0, "expected_uniform": 0})
        self.assertEqual(r["checkpoints"]["net_node_seconds"], 0)


class Costs(unittest.TestCase):
    def test_guard_and_deadline_equality(self):
        exact = single([(6600, "a")], duration=480, policy=Policy(3, guard_s=120))
        late = single([(6600, "a")], duration=480, policy=Policy(3, guard_s=121))
        self.assertEqual(exact["checkpoints"]["saved_node_seconds"], 13200)
        self.assertEqual(late["checkpoints"]["saved_node_seconds"], 0)
        self.assertEqual(late["checkpoints"]["spent_node_seconds"], 960)
        self.assertEqual(exact["incidents"]["warned"], 0)

    def test_two_writes_one_benefit(self):
        r = single([(1200, "a"), (5400, "a")], policy=Policy(3, interval_s=3600))
        self.assertEqual(r["checkpoints"], {
            "extra_writes": 2, "spent_node_seconds": 240,
            "saved_node_seconds": 3600, "net_node_seconds": 3360})

    def test_later_periodic_checkpoint_replaces_earlier_extra_one(self):
        r = single([(1800, "a")], policy=Policy(3, interval_s=3600))
        self.assertEqual(r["checkpoints"]["net_node_seconds"], -120)

    def test_late_write_does_not_erase_a_completed_one(self):
        r = single([(1000, "a"), (7199, "a")])
        self.assertEqual(r["checkpoints"]["saved_node_seconds"], 2000)
        self.assertEqual(r["checkpoints"]["extra_writes"], 2)

    def test_noninterrupted_jobs_also_pay(self):
        jobs = [Job("ok", 300, 4000, ("rack",), 32, 90)]
        r = evaluate(jobs, [], [Warning(300, "rack"), Warning(4000, "rack")], Policy(2))
        self.assertEqual(r["checkpoints"]["net_node_seconds"], -2880)
        self.assertEqual(r["incidents"]["total"], 0)


class Validation(unittest.TestCase):
    def test_duplicates_and_unknown_ids(self):
        j = Job("job", 0, 1000, ("a",), 1, 60)
        loss = Loss("job", "i", 500)
        w = Warning(1, "a")
        for jobs, losses, warnings in [
            ([], [], []), ([j, j], [], []), ([j], [loss, loss], []),
            ([j], [Loss("missing", "i", 100)], []), ([j], [], [w, w]),
            ([j], [], [Warning(1, "other")]),
        ]:
            with self.subTest(jobs=jobs, losses=losses, warnings=warnings):
                with self.assertRaises(ValueError):
                    evaluate(jobs, losses, warnings, Policy(1))

    def test_bad_units_and_durations(self):
        with self.assertRaises(ValueError):
            Job("j", 4, 3, ("a",), 1, 10)
        with self.assertRaises(ValueError):
            Job("j", 0, 1, ("a", "a"), 1, 1)
        with self.assertRaises(ValueError):
            Job("j", 0, 1, ("a",), 1, 0)
        with self.assertRaises(ValueError):
            Policy(1, guard_s=-1)
        with self.assertRaises(ValueError):
            Warning(1.5, "a")
