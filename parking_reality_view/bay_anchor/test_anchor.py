import unittest,numpy as np
from geom_anchor import *
class APX(unittest.TestCase):
    def test_center(self):
        q=[(0,0),(12,0),(12,8),(0,8)];c,a=center(q);self.assertTrue(np.allclose(c,[6,4]));self.assertEqual(a,96);self.assertTrue(np.allclose(center(q[::-1])[0],c))
    def test_degenerate(self):
        with self.assertRaises(ValueError):center([(1,1),(1,1),(1,1)])
    def test_inclusion(self):
        p=[(0,0),(10,0),(8,9),(0,9)];self.assertTrue(inside([5,5],p));self.assertTrue(inside([0,4],p));self.assertFalse(inside([11,4],p))
    def test_features_translation(self):
        p=np.eye(5,dtype=np.uint8);a=features([0,0,5,5],(0,0,p));b=features([50,30,55,35],(50,30,p));self.assertTrue(np.allclose(a,b))
    def test_ridge(self):
        x=np.tile(np.arange(14),(10,1));y=np.tile([.4,.6],(10,1));f=train(x,y);ps=positions([10,20,20,40],x[0],f);self.assertTrue(np.allclose(ps['M'],[14,32]));self.assertTrue(np.allclose(ps['M'],ps['K']))
    def test_empty(self):
        self.assertEqual(len(features([0,0,1,1],(0,0,np.zeros((0,0),np.uint8)))),14)
if __name__=='__main__':unittest.main()

