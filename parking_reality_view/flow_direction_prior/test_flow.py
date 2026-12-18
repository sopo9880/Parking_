import unittest,numpy as np
from flow import *
def xy(x,y):return np.array([x,y],float)
def item(j,v,g=1):return (j,g,xy(0,0),xy(2,0),xy(*v))
def q():return [(0,0,xy(0,0),xy(2,0),xy(2,0))]
class Test(unittest.TestCase):
 def test_empty(self):_,k,a=solve([],q())[0];self.assertEqual(k,0);self.assertTrue(np.allclose(a,[[4,0]]*4))
 def test_same_track(self):_,k,a=solve([item(1,(5,1),0)],q())[0];self.assertEqual(k,0)
 def test_no_duplicate(self):self.assertEqual(solve([item(i,(1,2)) for i in range(8)],q())[0][1],1)
 def test_midway(self):
    _,k,a=solve([item(1,(2,2)),item(2,(2,2),2)],q())[0];self.assertEqual(k,2);self.assertTrue(np.allclose(a[3],[3,1]))
 def test_far(self):
    b=[(1,1,xy(200,0),xy(2,0),xy(4,2))];self.assertEqual(solve(b,q())[0][1],0)
 def test_times(self):
    t=np.arange(101);p=np.array([t*1.,t*0.]).T;b,qs=historical(t,p,t*0,100);self.assertTrue(all(w[0]+10<50 for w in b));self.assertTrue(all(w[0]>=50 and w[0]%10==0 for w in qs));self.assertTrue(len(b)>0 and len(qs)>0)
 def test_stationary(self):
    t=np.arange(101);self.assertEqual(historical(t,np.zeros((101,2)),t*0,100),([],[]))
if __name__=='__main__':unittest.main()
