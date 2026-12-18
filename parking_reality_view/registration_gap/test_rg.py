import unittest,itertools,numpy as np
from rg_math import *
class Tests(unittest.TestCase):
 def pts(self):return np.float32(list(itertools.product((50.,140.,240.,410.,480.,570.),(45.,130.,235.,300.))))
 def test_none(self):a=self.pts()[:0];self.assertFalse(direct(a,a));self.assertEqual(infer(a,a)[:3],(False,False,False))
 def test_flat_support(self):a=self.pts()[:4];self.assertFalse(support(a,a))
 def test_identity(self):a=self.pts();j,b,l,d=infer(a,a);self.assertTrue(j and b and not l);self.assertLess(np.abs(d).max(),1e-7)
 def test_known(self):a=self.pts();b=a+DELTA.astype(np.float32);self.assertFalse(direct(a,b));j,k,l,d=infer(a,b);self.assertTrue(k and l and not j);self.assertLess(np.abs(d-DELTA).max(),1e-5)
 def test_extreme_scale(self):a=self.pts();self.assertFalse(infer(a,a*1.5)[1])
 def test_location_window(self):a=self.pts();self.assertTrue(direct(a,a+[25,15]));self.assertFalse(direct(a,a+[26,15]))
if __name__=='__main__':unittest.main()

