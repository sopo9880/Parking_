import unittest,numpy as np
from crop import *
class Test(unittest.TestCase):
 def test_mid(self):self.assertEqual(middle(list(range(8)),2),[2,6])
 def test_size(self):self.assertEqual(bounds([30,30,50,50],100,90),(27,27,53,53))
 def test_mirror(self):self.assertEqual(bounds([30,30,50,50],100,90,True),(47,27,73,53))
 def test_clip(self):self.assertEqual(bounds([-1,0,3,4],4,4),(0,0,4,4))
 def test_hist(self):
  a=np.zeros((1,128,128,3),np.uint8);a[:,:,:,1]=255;b=hist(a)[0];self.assertEqual((b[0],b[15],b[16]),(1,1,1));self.assertEqual(b.sum(),3)
 def test_balance(self):
  f=train([[1.],[1.],[1.],[1.]],[-1,1,1,1]);self.assertAlmostEqual(float(score(f,np.array([[1.]]))[0]),0)
 def test_order(self):
  f=train(np.array([[-2.],[-1.],[1.],[2.]]),[-1,-1,1,1]);self.assertTrue((score(f,np.array([[-1.],[1.]]))>0).tolist()==[False,True])
 def test_tie(self):self.assertEqual(choose([1,1,1],[6,9,1],2),[1,6])
if __name__=='__main__':unittest.main()
