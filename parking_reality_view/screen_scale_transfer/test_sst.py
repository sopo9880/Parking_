import unittest,numpy as np
from sst_stats import channel,independent
class Test(unittest.TestCase):
 def test_exact(self):self.assertEqual(channel([1,1],[1,1])['exact'],2)
 def test_change(self):self.assertEqual(channel([1,2,1],[1,1,1])['false_change'],2)
 def test_real(self):self.assertEqual(channel([1,2],[1,2])['false_change'],0)
 def test_size(self):self.assertEqual(channel([5,1],[2,2])['false_size'],4)
 def test_bias(self):self.assertEqual(channel([1,5],[3,4])['ae'],3)
 def test_same(self):
    r=np.random.default_rng(79)
    for i in range(31):
        p=r.integers(0,20,94);y=r.integers(0,20,94);self.assertEqual(channel(p,y),independent(p,y))
 def test_one(self):self.assertEqual(channel([1],[2])['stable_pairs'],0)
if __name__=='__main__':unittest.main()
