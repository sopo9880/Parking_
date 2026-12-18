from oracle import *
from itertools import product
import unittest,random
def sample(n,seed):
 r=random.Random(seed);return [[{k for k in range(8) if r.random()<.22} for j in range(3)] for t in range(n)]
class T(unittest.TestCase):
 def test_budget(self):self.assertFalse(feasible([0,1],3))
 def test_range(self):self.assertFalse(feasible([3],1))
 def test_blackout(self):self.assertFalse(feasible([0,1]*3,6))
 def test_valid(self):self.assertTrue(feasible([0,0,0,0,1,2],6))
 def test_empty(self):self.assertEqual(solve([[set(),set(),set()]]*7)[1]['feasible'],0)
 def test_same(self):self.assertEqual(solve([[{1},{1},{1}]]*7)[1]['feasible'],1)
 def test_no_double(self):self.assertEqual(measure([[{1},set(),{1}]]*4,[0,2,0,2]),1)
 def test_brute(self):
  for n in [2,6,7]:
   for seed in [14,26,37,48,59]:
    x=sample(n,seed);best=max(measure(x,z) for z in product(range(3),repeat=n) if feasible(z,n));out=solve(x)[1];self.assertEqual(best,out['feasible']);self.assertEqual(best,out['bound'])
if __name__=='__main__':unittest.main()
