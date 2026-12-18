import unittest,numpy as np
from routebridge import *
class Tests(unittest.TestCase):
 def setUp(self):self.b=np.array([[-1.,0],[0,0],[4,0],[5,0]]);self.y=np.array([2.,0])
 def model(self,labels,dy=1):return train([self.b]*len(labels),[self.y+[0,dy]]*len(labels),labels)
 def test_constant_speed(self):
    l,h,f=basis(self.b);np.testing.assert_allclose(l,h);np.testing.assert_allclose(h,[2,0])
 def test_velocity_sign(self):
    b=self.b.copy();b[3]=[4,0];np.testing.assert_allclose(basis(b)[1],[2.5,0])
 def test_shape(self):
    with self.assertRaises(ValueError):basis(self.b[:3])
 def test_finite(self):
    b=self.b.copy();b[0,1]=np.nan
    with self.assertRaises(ValueError):basis(b)
 def test_scaled(self):np.testing.assert_allclose(basis(self.b)[2],[0,0,1,0,.5,0,.5,0])
 def test_clip_support(self):
    a,s=bridge(self.model([0]*7),self.b);self.assertFalse(any(s.values()));np.testing.assert_allclose(a['K'],self.y)
 def test_few(self):
    a,s=bridge(self.model([0,0,1,1]),self.b);self.assertFalse(any(s.values()))
 def test_residual(self):
    a,s=bridge(self.model([0,0,0,1,1]),self.b);self.assertTrue(all(s.values()));np.testing.assert_allclose(a['K'],[2,1])
 def test_local_far(self):
    a,s=bridge(self.model([0,0,0,1,1]),self.b+[120,60]);self.assertEqual(s,{'G':True,'K':False});np.testing.assert_allclose(a['G']-a['K'],[0,1])
 def test_cases_do_not_read_middle(self):
    x=np.zeros((65,2,2));x[15,0]=np.nan;x[0,1]=np.nan;self.assertEqual([(t,j)for t,j,b in cases(x,2)],[(5,0),(35,0),(35,1)])
 def test_dist_rank(self):
    x={};add(x,'L',np.array([.3,.4]),np.zeros(2));self.assertEqual(x,{'L':{'500':1}});self.assertEqual(pct({'1':9,'1001':1},.9),1);self.assertIsNone(pct({},.5))
if __name__=='__main__':unittest.main()
