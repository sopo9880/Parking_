import unittest,random
from brackets import *
from oracle import oracle
class Cases(unittest.TestCase):
    def test_asymmetric(self):self.assertEqual(probe_bounds((30,12,39)),(-27,-18))
    def test_bad_order(self):
        with self.assertRaises(ValueError):probe_bounds((3,6,2))
    def test_need_bracket(self):
        for p in ([],[(1,-1,1)],[(5,-1,1)]):self.assertIsNone(envelope(3,p))
    def test_inside_step(self):
        self.assertEqual(envelope(3,[(1,-2,1),(4,38,41)]),(-2,41))
    def test_pair_hulls(self):
        r=random.Random(18)
        for _ in range(700):
            q=[(i,a:=r.randrange(-12,12),a+r.randrange(20)) for i in (1,2,4,5)]
            hull=[(min(x[1],y[1]),max(x[2],y[2])) for x in q[:2] for y in q[2:]]
            l=max(a for a,_ in hull);h=min(b for _,b in hull)
            self.assertEqual(envelope(3,q),(l,h) if l<=h else None)
    def test_indistinguishable_passive(self):
        # Both send/receive histories have exactly the same stamp and arrival.
        s=list(range(20,40));trace=lambda off,delay:[(x+delay,x+off) for x in s]
        world1=trace(0,6);world2=[(x+4+2,x+4-4) for x in s]
        self.assertEqual(world1,world2);self.assertNotEqual(0,-4)
    def test_bounce_counterexample(self):
        z=envelope(3,[(1,0,0),(5,0,0)])
        self.assertEqual(z,(0,0));self.assertFalse(z[0]<=-40<=z[1])
    def test_point_choice(self):
        self.assertEqual(select([[(3,3,1)],[(8,8,2)],[(13,13,3)]],18),(1,2,3))
        self.assertIsNone(select([[(3,3,1)],[(8,8,2)],[(13,14,3)]],18))
    def test_future_old(self):
        for v in (-100,3):self.assertIsNone(select([[(v,v,1)]]*3,2))
    def test_outside(self):
        self.assertEqual(proposals([],[]),{m:[] for m in MODES})
    def test_monotone_bound(self):
        rng=random.Random(91)
        for _ in range(800):
            a,b=sorted(rng.sample(range(-30,31),2));real=rng.randrange(a,b+1)
            p=[(i,off-rng.randint(0,7),off+rng.randint(0,8)) for i,off in ((1,a),(2,a),(4,b),(5,b))]
            lo,hi=envelope(3,p);self.assertLessEqual(lo,real);self.assertGreaterEqual(hi,real)
if __name__=='__main__':unittest.main()
