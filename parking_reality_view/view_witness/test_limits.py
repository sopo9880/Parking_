"""Check independent inequalities, including a counterexample to interval-wise scoring."""
from itertools import product, pairwise
from random import Random
import unittest
from limits import measures, limits, families, transitions


class Bounds(unittest.TestCase):
    def test_pointwise(self):
        v=measures([{1},{5},{1,4},{2,3}],[2]*4)
        self.assertEqual([v[k] for k in ('always_low','always_high','gap','exact_ceiling')],[1,1,1,1])
        self.assertEqual(v['absolute_floor'],5)
        self.assertEqual(v['squared_floor'],11)

    def test_conflicting_adjacent_intervals(self):
        t=transitions([{1},{1,2},{2}],[1,1,1])
        self.assertEqual(t['separate_ceiling']['all_amount'],2)
        self.assertEqual(t['compatible_ceiling']['all_amount'],1)
        self.assertEqual(t['spurious_minimum'],1)

    def test_one_correct_sum_three_wrong_views(self):
        r=limits([({2},{2},{5},{9})],[(4,1,4,9)])
        self.assertEqual((r['sum_attainable_without_joint'],r['simultaneous_ceiling']),(1,0))
        self.assertEqual(r['unavoidable_by_panel'],[0,0,0,1])

    def test_bruteforce(self):
        rng=Random(268107)
        for _ in range(40):
            options=[set(rng.choices(range(4),k=3)) for _ in range(5)]
            y=[rng.randrange(4) for _ in options]
            gt=[b-a for a,b in pairwise(y)]
            r=transitions(options,y)
            all_scores=[]
            for path in product(*options):
                pairs=list(zip(gt,[b-a for a,b in pairwise(path)],strict=True))
                all_scores.append((sum(a==b for a,b in pairs),sum(a!=0 and a==b for a,b in pairs),
                                   sum(a*b>0 for a,b in pairs),sum(a==b==0 for a,b in pairs)))
            self.assertEqual(list(r['compatible_ceiling'].values()),[max(v) for v in zip(*all_scores)])

    def test_incomplete(self):
        with self.assertRaises(ValueError):families([])
        with self.assertRaises(ValueError):measures([set()],[1])
        with self.assertRaises(ValueError):transitions([{1}],[])
