from itertools import product,permutations
from collections import defaultdict
import unittest
from sets import Pattern, bounds, pivot_limits, enumerate_profiles, profile_report, union_ids, min_edit


class Sets(unittest.TestCase):
    def test_integer_enumeration(self):
        groups=defaultdict(set)
        for v in product(range(4),repeat=7):
            x=Pattern(*v)
            if max(x.panels)<=3:groups[x.panels,sum(v)].add(x)
        for m in product(range(4),repeat=3):
            for t in range(10):
                self.assertEqual(set(enumerate_profiles(m,t)),groups[m,t])

    def test_intersection_limits_and_gaps(self):
        groups=defaultdict(set)
        pivots=defaultdict(set)
        for v in product(range(4),repeat=7):
            x=Pattern(*v)
            if max(x.panels)>3:continue
            groups[x.panels,x.inclusive].add(sum(v))
            i,j,k=x.inclusive
            for c,(a,b) in enumerate([(i,j),(i,k),(j,k)]):
                pivots[x.panels,c,a,b].add(sum(v))
        for key,unions in groups.items():
            a,b=bounds(*key)
            self.assertEqual(unions,set(range(a,b+1)))
        for key,unions in pivots.items():
            a,b=pivot_limits(*key)
            self.assertEqual(unions,set(range(a,b+1)))

    def test_no_identity_needed_and_triple_counted_twice(self):
        h=union_ids([{1,2,3},{2,3,4},{1,3,4}])
        self.assertEqual(h.inclusive,(2,2,2))
        self.assertEqual(h.abc,1)
        self.assertEqual(h.excess,5)
        self.assertEqual(h.shared_objects,4)
        self.assertEqual(h.panels,(3,3,3))

    def test_counterexample(self):
        x=Pattern(1,1,1,0,0,0,1)
        z=Pattern(0,0,0,1,1,1,0)
        self.assertEqual((x.panels,x.inclusive),(z.panels,z.inclusive))
        self.assertEqual(bounds(x.panels,x.inclusive),(3,4))
        self.assertEqual((sum(x),sum(z)),(4,3))

    def test_label_symmetry(self):
        for p in permutations((4,6,8)):
            self.assertEqual(profile_report(p,12)['patterns'],profile_report((4,6,8),12)['patterns'])
            self.assertEqual(profile_report(p,12)['worst_remaining_given_union_and_pairs']['ab_ac_bc'],1)

    def test_tree(self):
        for a,b,c in product(range(3),repeat=3):
            for u in range(max(a,b,c),a+b+c+1):
                d=a+b+c-u
                ways=0 if d>b else max(0,min(a,d)-max(0,d-c)+1)
                self.assertEqual(ways,profile_report((a,b,c),u)['tree_patterns'])

    def test_unsupported(self):
        for values in [(-1,1,1),(2,3),(2.,1,1),(False,1,1)]:
            with self.assertRaises(ValueError):bounds(values)
        with self.assertRaises(ValueError):bounds((1,2,3),(2,2,0))
        self.assertFalse(profile_report((2,2,2),1)['feasible'])

    def test_edit(self):
        a=Pattern(1,1,1,0,0,0,1)
        self.assertEqual(min_edit(a,a),0)
        self.assertEqual(min_edit(a,Pattern(2,1,1,0,0,0,0)),1)
        self.assertEqual(min_edit(a,Pattern(1,1,1,1,1,0,1)),2)


if __name__=='__main__':unittest.main()
