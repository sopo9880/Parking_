import unittest
from public import counterfactuals, summarize


class PositionCheck(unittest.TestCase):
    def test_three_and_pair_only(self):
        a={1:{11,12},2:{11,13},3:{11,14}}
        b={1:{11,12},2:{11,12+2},3:{12,14}}
        x=counterfactuals(a,a,[])
        y=counterfactuals(b,b,[])
        self.assertEqual(x['true_triple'],1)
        self.assertEqual(y['true_triple'],0)
        for r in (x,y):
            self.assertEqual(r['counts']['pair_subtraction'],3)
            self.assertEqual(r['ambiguous_width'],1)
        self.assertEqual(x['counts']['oracle_links'],4)
        self.assertEqual(y['counts']['oracle_links'],3)

    def test_correct_count_hides_wrong_merge(self):
        a={1:{1},2:{1,2},3:set()}
        r=counterfactuals(a,a,[((1,1),(2,2))])
        self.assertEqual(r['terms']['learned_wrong_merge'],1)
        self.assertEqual(r['terms']['learned_split'],1)
        self.assertEqual(r['counts']['learned'],2)
        self.assertEqual(r['exact_locations']['learned'],0)

    def test_one_link_is_not_a_triple(self):
        a={1:{11},2:{11},3:{11}}
        z={1:{11},2:set(),3:set()}
        r=counterfactuals(a,z,[((1,11),(2,11))])
        self.assertEqual(r['counts']['oracle_panel'],2)
        self.assertEqual(r['terms']['peer_covers_missing_view'],2)
        self.assertEqual(r['terms']['union_covered_on_true_view'],1)
        self.assertEqual(r['exact_locations']['learned'],1)

    def test_bad_view_and_missed_location(self):
        a={1:{11,13},2:set(),3:{14}}
        z={1:set(),2:{11},3:{14,20}}
        r=counterfactuals(a,z,[])
        self.assertEqual(r['terms']['union_correct_code_only_on_wrong_view'],1)
        self.assertEqual(r['terms']['union_missing'],1)
        self.assertEqual(r['terms']['union_false'],1)
        self.assertEqual(r['terms']['peer_covers_missing_view'],0)
        stats=summarize([dict(r,inconsistent_positions=2)])
        self.assertEqual(stats['scenarios']['learned']['wrong_location_or_grouping_at_exact'],1)

    def test_empty(self):
        a={1:set(),2:set(),3:set()}
        r=counterfactuals(a,a,[])
        self.assertTrue(all(v==0 for v in r['counts'].values()))
        self.assertEqual(r['ambiguous_width'],0)


if __name__=='__main__':unittest.main()
