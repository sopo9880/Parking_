import unittest
import numpy as np
from estimate import *
class Test(unittest.TestCase):
 def test_empty(self):
    x=np.zeros((0,2),np.float32);self.assertIsNone(solve(x,x,(80,160)))
 def test_exact(self):
    p=np.array([(x,y) for x in range(5,640,40) for y in range(5,480,40)],np.float32);q=p+np.array([7,-3],np.float32)
    m=solve(p,q,(480,640),True);self.assertTrue(np.allclose(at(m,p),q))
 def test_local(self):
    p=np.array([(x,y) for x in range(10,32) for y in range(10,25)],np.float32);self.assertIsNone(solve(p,p,(480,640),True))
 def test_noref(self):
    p=np.array([(x,y) for x in range(4,640,40) for y in range(5,480,40)],np.float32);self.assertIsNone(solve(p,p,(480,640),True,np.ones((480,640),np.uint8)))
 def test_null(self):
    im=np.full((240,320),128,np.uint8)
    for k in ('O','S'):
        f=features(im,k);p,q=matches(f,f,k=='O');self.assertEqual(len(p),0)
 def test_compose(self):
    p=points((400,640));a=np.array([[.99,-.1,3],[.1,.99,1]]);b=np.array([[1,0,5],[0,1,-4]]);c=(np.vstack([a,[0,0,1]])@np.vstack([b,[0,0,1]]))[:2];self.assertTrue(np.allclose(at(a,at(b,p)),at(c,p)))
if __name__=='__main__':unittest.main()

