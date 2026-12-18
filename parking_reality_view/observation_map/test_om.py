import unittest
import numpy as np
from core import *
class Test(unittest.TestCase):
 def test_grid(self):
    m=np.ones((13,19),np.uint8);self.assertTrue(np.array_equal(cells(m),areas((19,13))))
 def test_single(self):
    m=np.zeros((24,32),np.uint8);m[-1,-1]=1;self.assertEqual(cells(m)[-1],1);self.assertEqual(cells(m).sum(),1)
 def test_roi(self):
    self.assertEqual(sum(inside((32,24),(1,1,5,5))),4);self.assertEqual(sum(inside((32,24),None)),192)
 def test_tie(self):
    a=np.array([4,4]);x,k=classify([[1,0],[0,0],[0,0],[1,0]],a,np.ones(2,bool));self.assertEqual(x['M'].tolist(),[True,False]);self.assertEqual(k['D'].tolist(),[False,True]);self.assertEqual(k['Q'].tolist(),[False,True])
 def test_ignored(self):
    a=np.ones(5)*8;x,k=classify([[3,2,3,0,8],[0]*5,[0,0,3,0,0],[0,2,3,0,0]],a,np.array([1,0,1,1,0],bool));self.assertEqual(sum(k['Q'][[0,2,3]]),2)
 def test_exact(self):
    rng=np.random.default_rng(10)
    for _ in range(40):
        t,p,u=rng.uniform(size=(3,192))>.35;self.assertEqual(counts(t,p,u),independent(t,p,u))
if __name__=='__main__':unittest.main()

