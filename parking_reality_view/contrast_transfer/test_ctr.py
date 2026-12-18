import unittest
from photometry import gamma,brightness,bands,arms,np
from ctr_stats import percentile,f
class Test(unittest.TestCase):
 def test_equal_rank(self):self.assertEqual(list(bands([10]*8).values()),['low']*2+['mid']*4+['high']*2)
 def test_shuffle(self):self.assertEqual(bands([9,1,3,5]),{1:'low',2:'mid',3:'mid',0:'high'})
 def test_zero(self):self.assertEqual(brightness(np.zeros((64,64,3),np.uint8)),0)
 def test_full(self):self.assertEqual(brightness(np.full((64,64,3),255,np.uint8)),255)
 def test_gamma(self):self.assertGreater(gamma(np.full((64,64,3),64,np.uint8)).min(),64)
 def test_arms(self):
    x=np.random.default_rng(5).integers(0,256,(64,64,3),dtype=np.uint8);v=arms(x);self.assertEqual(set(v),set('ORCG'));self.assertTrue(np.array_equal(v['O'],x));self.assertFalse(np.array_equal(x,v['R']))
 def test_interpolation(self):self.assertEqual(percentile([3,1,2,4],.5),2.5);self.assertAlmostEqual(f(dict(t50=1,pred=1,gt=2)),2/3)
if __name__=='__main__':unittest.main()

