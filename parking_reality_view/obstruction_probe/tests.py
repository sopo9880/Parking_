import unittest,numpy as np
from vop import *
class Test(unittest.TestCase):
 def test_center(self):
  p=grid([[.1,.1,.2,.2]]);self.assertEqual(p.shape,(1,25,2));self.assertEqual(list(p[0,12]),[192,108])
 def test_clip(self):self.assertTrue((grid([[-.5,-.5,0,0]])==0).all())
 def test_center_needed(self):
  a=np.ones((1,25),bool);a[0,12]=False;self.assertFalse(warn(a)[0])
 def test_majority(self):
  a=np.zeros((1,25),bool);a[0,1:13]=True;self.assertFalse(warn(a)[0]);a[0,13]=True;self.assertTrue(warn(a)[0])
 def test_order(self):self.assertEqual(quota(np.ones((3,25),bool),1,[6,1,8]),{1})
 def test_clipref(self):self.assertFalse(verified(grid([[0,0,1,1]]),[0,0,640,360])[0])
 def test_inclusive(self):
  p=np.array([[[0,0],[10,0],[5,5],[10,10],[11,9]]]);self.assertEqual(projected(p,[dict(segmentation=[[0,0,10,0,10,10,0,10]])]).tolist(),[[True,True,True,True,False]])
 def test_boxes(self):
  a=np.array([[[0,0],[4,2],[2,4]]]);self.assertEqual(boxhits([[0,0,4,4]],a).tolist(),[[True,False,False]])
if __name__=='__main__':unittest.main()
