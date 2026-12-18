import unittest,numpy as np
from kr_math import *
class Test(unittest.TestCase):
 def initial(self):
    t=np.arange(11);p=np.column_stack((t,t*0));return t,p
 def test_uniform(self):
    t,p=self.initial();f,c,a,M,s=inp(t,p,10,5,0);self.assertTrue(np.allclose(c,[10,0]) and np.allclose(c,a));self.assertEqual(f[-1],1)
 def test_rotate(self):
    t,p=self.initial();z=np.array([[0.,-1.],[1.,0.]]);x,*_=inp(t,p,10,5,0);y,*_=inp(t,p@z,10,5,0);self.assertTrue(np.allclose(x,y))
 def test_gap(self):
    t,p=self.initial();sel=[0,5,10];a=inp(t,p,10,5,0)[0];b=inp(t[sel],p[sel],2,1,0)[0];self.assertTrue(np.allclose(a[:-1],b[:-1]));self.assertAlmostEqual(b[-1],3/11)
 def test_mirror(self):
    x=np.arange(24.).reshape(2,12);y=x[:,:2].copy();a,b=mirror(x,y);c,d=mirror(a,b);self.assertTrue(np.array_equal(c,x) and np.array_equal(d,y))
 def test_zero(self):
    x=np.zeros((4,12));w=model(x,np.zeros((4,2)),np.ones(4));p=predict(x[0],np.array([6,2.]),np.eye(2),2,w);self.assertTrue(np.allclose(p['K'],[6,2]))
 def test_bound(self):
    x=np.zeros((4,12));w=model(x,np.full((4,2),100.),np.ones(4));p=predict(x[0],np.zeros(2),np.eye(2),3,w);self.assertAlmostEqual(np.linalg.norm(p['K']),6)
if __name__=='__main__':unittest.main()
