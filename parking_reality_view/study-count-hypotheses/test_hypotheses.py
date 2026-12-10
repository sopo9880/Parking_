"""Check alternate contribution, losses and simultaneous separate boxes."""
import unittest

from hypothesize import Alternative, Counts, separation


class CountHypothesisTests(unittest.TestCase):
    def pair(self):
        state=Counts(18)
        state.remember("existing",1)
        state.remember("new",1)
        state.alternatives.append(Alternative("existing","new",25,{}))
        return state

    def test_same_observation_branch_debits_only_after_both_lose(self):
        for first,second in (("existing","new"),("new","existing")):
            s=self.pair()
            self.assertEqual((s.range_now()["lower"],s.range_now()["upper"]),(19,20))
            s.remember(first,-1)
            self.assertEqual((s.range_now()["lower"],s.range_now()["upper"]),(19,19))
            s.remember(second,-1)
            self.assertEqual((s.range_now()["lower"],s.range_now()["upper"]),(18,18))
            self.assertEqual(s.range_now()["closed_unresolved"],1)

    def test_resolving_separate_cars_changes_current_display_only(self):
        s=self.pair()
        s.alternatives[0].resolved=True
        s.display_delta(19,40,"SEPARATE_OBSERVATION_NOW_SUPPORTED")
        self.assertEqual(s.display,[{"t":40,"delta":1,"reason":"SEPARATE_OBSERVATION_NOW_SUPPORTED"}])
        s.remember("existing",-1)
        self.assertEqual(s.range_now()["lower"],19)

    def test_separation_uses_only_shared_timestamp_in_same_view(self):
        a={"camera":"left","chain":"a","path":[[1,[]]],"last_detection":3}
        b={"camera":"left","chain":"b","path":[[1,[]]],"last_detection":3}
        raw={"left":{"a":[[2,[10,10,20,20]],[3,[12,10,22,20]]],
                     "b":[[2,[50,10,60,20]],[3,[52,10,62,20]]]}}
        events={"existing":[a],"new":[b]}
        self.assertFalse(separation("existing","new",events,raw,2))
        self.assertTrue(separation("existing","new",events,raw,3))
        b["camera"]="another"
        self.assertFalse(separation("existing","new",events,raw,3))

    def test_initial_presence_debit_is_not_applied_twice(self):
        s=Counts(18)
        s.remember("initial",-1)
        with self.assertRaises(ValueError):
            s.remember("initial",-1)
        self.assertEqual(s.range_now()["lower"],17)


if __name__=="__main__":
    unittest.main()
