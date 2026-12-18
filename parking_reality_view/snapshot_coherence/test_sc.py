import unittest,random
from snap import choose,replay
from audit import evaluate
class Cases(unittest.TestCase):
    def test_missing(self):
        for m in 'ANEB':self.assertIsNone(choose([[],[],[]],m))
    def test_singletons(self):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    v=[[(n,7)] for n in (a,b,c)]
                    for m in 'ANEB':self.assertEqual(choose(v,m),evaluate(v,m))
    def test_random_oracle(self):
        rng=random.Random(7)
        for _ in range(2000):
            vs=[[(rng.randrange(-3,6),i*37+k) for k in range(rng.randrange(8))] for i in range(3)]
            for m in 'ANEB':self.assertEqual(choose(vs,m),evaluate(vs,m))
    def test_not_arrived(self):
        e=[(20,i,4,100+i) for i in range(3)]
        self.assertTrue(all(r['B'] is None for _,r in replay(e,20)))
    def test_future(self):
        e=[(0,i,12,i) for i in range(3)]
        r=dict(replay(e,25));self.assertIsNone(r[11]['B']);self.assertIsNotNone(r[12]['B']);self.assertIsNone(r[21]['B'])
    def test_reorder_and_duplicate(self):
        v=[[(7,5),(5,1),(7,9),(6,10)]]*3
        self.assertEqual(choose(v,'A')[0],(6,10));self.assertEqual(choose(v,'N')[0],(7,9))
    def test_exact_before_fuzzy_at_equal_floor(self):
        self.assertEqual([z[0] for z in choose([[(1,1),(2,2)],[(1,4)],[(1,7)]],'B')],[1,1,1])
    def test_no_extrapolation(self):
        self.assertIsNone(choose([[(1,0)],[(2,1)],[(3,3)]],'B'))
if __name__=='__main__':unittest.main()
