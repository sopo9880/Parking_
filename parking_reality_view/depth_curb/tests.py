import unittest,numpy as np
from curb import *
class T(unittest.TestCase):
 def plane(self):
  y,x=np.indices((120,120));return .2*x+.8*y
 def test_plane(self):
  z=self.plane();r=fit(z,np.full(z.shape,6),np.full(z.shape,3.));self.assertTrue(np.all(r[0]))
 def test_empty(self):
  z=self.plane();self.assertIsNone(fit(z,np.full(z.shape,11),np.full(z.shape,3.)));self.assertIsNone(fit(z*0,np.full(z.shape,6),np.full(z.shape,3.)))
 def test_robust(self):
  z=self.plane();z[50:59,45:55]+=300;r=fit(z,np.full(z.shape,6),np.full(z.shape,3.));self.assertFalse(r[0][53,47]);self.assertTrue(r[0][85,47])
 def test_candidate(self):
  z=self.plane();a=np.full(z.shape,6);b=np.full(z.shape,11);m=np.full(z.shape,3.);m[85,2]=.2;m[20,1]=.1;idx,r,ok=freeze(a,b,m,z);self.assertTrue(ok);self.assertEqual(idx.tolist(),[85*120+2]);self.assertEqual(r['K'].tolist(),[1])
 def test_unanswered(self):
  x=np.zeros((20,30));idx,arms,ok=freeze(x+6,x+11,x,x);self.assertFalse(ok);self.assertTrue((arms['E']==-1).all());self.assertGreater(len(idx),0)
 def test_other(self):
  r=summary(np.array([1,0,1,0,-1,1]),np.array([3,4,4,8,3,11]));self.assertEqual((r['issued'],r['correct'],r['pavement_as_road'],r['raw_issued']),(4,2,1,5))
 def test_ties(self):self.assertEqual(np.lexsort(([4,6,7],[-.3,-.5,-.5])).tolist(),[1,2,0])
if __name__=='__main__':unittest.main()

