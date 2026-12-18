import unittest,numpy as np
from slot import *
class Tests(unittest.TestCase):
 def test_unit(self):self.assertEqual(float(np.linalg.norm(unit([0,0]))),0);self.assertAlmostEqual(float(np.linalg.norm(unit([3,4]))),1)
 def test_uniform(self):g,h=describe(np.full((87,149),200,np.uint8));self.assertEqual((len(g),len(h)),(192,384));self.assertEqual(float(g@g+h@h),0)
 def test_margin(self):self.assertEqual(gate(np.array([.7,.69,.2]),.5),-1);self.assertEqual(gate(np.array([.72,.7,.2]),.7),0)
 def test_tie(self):self.assertEqual(gate(np.array([1.,1.,0.]),.5),-1)
 def test_unknown(self):self.assertEqual(gate(np.array([.4,.2,.0]),.5),-1)
 def test_calibration(self):r=np.repeat(np.eye(3)[:,None,:],12,axis=1);self.assertEqual(train(r),0);self.assertEqual(decide([r,r],[0,0],[np.eye(3)[1],np.eye(3)[2]]),[1,1,2,-1])
if __name__=='__main__':unittest.main()

