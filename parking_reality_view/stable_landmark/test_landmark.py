import unittest
from landmark import *
class Tests(unittest.TestCase):
 def test_grid(self):
    g=grid((360,640));self.assertEqual((96,2),g.shape);self.assertTrue((g.min(0)>=48).all())
 def test_budget(self):
    rng=np.random.default_rng(3);sel=layout([rng.integers(0,255,(360,640),np.uint8) for _ in range(4)]);self.assertEqual([len(set(sel[k])) for k in METHODS],[16,16,16,96])
 def test_full(self):
    rng=np.random.default_rng(6);a=rng.integers(0,255,(360,640),np.uint8);b=np.roll(a,(8,-13),(0,1));sel=layout([a]*3)
    for k,v in run(a,b,sel).items():np.testing.assert_array_equal(v,[-13,8])
 def test_refusal(self):
    a=np.full((360,640),69,np.uint8);sel=layout([a]*3);self.assertTrue(all(x is None for x in run(a,a,sel).values()))
 def test_localist(self):
    g=grid((360,640));ds=[(5,8)]*len(g);self.assertIsNone(combine(g,ds,[0,1,2,3,4]))
 def test_majority(self):
    g=grid((360,640));ds=[(3,9)]*len(g)
    for i in (2,3,9,14,30):ds[i]=(11,-7)
    np.testing.assert_array_equal(combine(g,ds,list(range(96))),[3,9])
if __name__=='__main__':unittest.main()

