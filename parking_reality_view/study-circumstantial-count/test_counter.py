import unittest

from counter import count_series, decide


class CounterTests(unittest.TestCase):
    policy = {"parking_dwell_s": 12, "exit_look_s": 20}

    def test_action_is_not_counter_time(self):
        events = [{"id": "park", "action_s": 24, "decision_s": 36, "delta": 1}]
        self.assertEqual(count_series(18, events, [20, 30, 40]), [18, 18, 19])
        self.assertEqual(count_series(18, events, [20, 30, 40], retrospective=True), [18, 19, 19])

    def test_exit_requires_elapsed_time_and_no_continuation(self):
        candidate = {"kind": "EXIT", "action_s": 10, "evidence_through_s": 29,
                     "continuation_or_repark": False, "outbound_aisle": True, "hold_passed": True,
                     "exterior_route": True}
        row = {"origin": "PREEXISTING_PARKED", "destination": "EXIT_CANDIDATE", "candidate": candidate}
        self.assertEqual(decide(row, self.policy, 40, True)[0], 0)
        candidate["evidence_through_s"] = 30
        self.assertEqual(decide(row, self.policy, 40, True)[::2], (-1, 30))
        candidate["continuation_or_repark"] = True
        self.assertEqual(decide(row, self.policy, 40, False)[0], 0)

    def test_only_aggressive_counter_accepts_parking_with_unverified_route(self):
        row = {"origin": "NEW_APPEARANCE", "destination": "PARKED",
               "candidate": {"kind": "PARK", "action_s": 24, "evidence_through_s": 36,
                             "hold_passed": True, "exterior_route": False}}
        self.assertEqual(decide(row, self.policy, 40, True)[0], 0)
        self.assertEqual(decide(row, self.policy, 40, False)[::2], (1, 36))
        row["origin"] = "PREEXISTING_PARKED"
        self.assertEqual(decide(row, self.policy, 40, False)[0], 0)

    def test_duplicate_event_refused(self):
        event = {"id": "same", "action_s": 1, "decision_s": 2, "delta": 1}
        with self.assertRaises(ValueError):
            count_series(18, [event, event], [0, 3])


if __name__ == "__main__":
    unittest.main()
