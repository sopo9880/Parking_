import unittest,numpy as np
from design import *
class Test(unittest.TestCase):
 def test_rank(self):self.assertEqual(rank([3,1,2],'a'),[1,2,0]);self.assertEqual(rank([1]*99,'a'),rank([1]*99,'a'))
 def test_budget(self):
    for n in (40,94,121):
        for a in 'UER':self.assertEqual(sum(k for g,k in groups(list(range(n)),a)),18)
 def test_phase(self):
    a=[systematic(94,i) for i in range(94)];self.assertTrue(all(len(set(v))==18 for v in a));self.assertTrue(np.all(np.bincount(np.array(a).ravel())==18))
 def test_constant(self):
    for a in 'UERTS':self.assertAlmostEqual(estimates([[2,1]]*94,list(range(94)),a,15,40)['Y']['rmse'],0,places=11)
 def test_bias(self):
    a=np.arange(94);y=np.array([a,a%2]).T;self.assertGreater(estimates(y,list(range(94)),'T',5,10)['Y']['bias'],30);self.assertAlmostEqual(estimates(y,list(range(94)),'R',5,10)['Y']['bias'],0)
 def test_perfect_strata(self):
    y=[[int(i>=30)+int(i>=60),0] for i in range(90)];self.assertAlmostEqual(estimates(y,list(range(90)),'E',5,10)['Y']['rmse'],0)
 def test_period(self):
    n=90;y=[[int(i%5==0),0] for i in range(n)];self.assertGreater(estimates(y,list(range(n)),'S',5,10)['Y']['rmse'],estimates(y,list(range(n)),'U',5,10)['Y']['rmse'])
if __name__=='__main__':unittest.main()

