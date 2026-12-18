import unittest,numpy as np
from noise_math import *
class Test(unittest.TestCase):
 def test_still(self):
    t=np.arange(11);self.assertEqual(test(t,np.tile([23.,7.],(11,1)),.4,.6),0.)
 def test_direct_likelihood(self):
    t=np.array([0,1,3,4,7,10]);p=np.stack([t+np.sin(t),np.cos(t)],axis=1);r=.59;s=.83
    cov=s*s*r**abs(t[:,None]-t);L=np.linalg.cholesky(cov);v=np.linalg.solve(L,p);rss=[]
    for X in (np.ones((len(t),1)),np.column_stack((np.ones(len(t)),t))):
        w=np.linalg.solve(L,X);coef=np.linalg.lstsq(w,v,rcond=None)[0];rss.append(np.square(v-w@coef).sum())
    self.assertAlmostEqual(test(t,p,s,r),rss[0]-rss[1],places=8)
 def test_scale(self):
    t=np.arange(11);p=np.column_stack((t**2,np.cos(t)));self.assertAlmostEqual(test(t,p,.8,.4),test(t,p*3,2.4,.4),places=8)
 def test_translation(self):
    t=np.arange(11);p=np.column_stack((t,np.sin(t)));self.assertAlmostEqual(test(t,p,.7,.2),test(t,p+9,.7,.2))
 def test_zeros(self):
    t=np.arange(40);x=np.zeros((len(t),2));self.assertEqual(fit(t,x,[t],20),(.05,0))
 def test_budget(self):
    t=np.arange(151);x=np.column_stack((t*.6,t*0));row,ms,s=choose(t,x,t*0,150);self.assertTrue(np.any(ms['C']));self.assertTrue(np.array_equal(ms['C'],ms['Q']))
if __name__=='__main__':unittest.main()
