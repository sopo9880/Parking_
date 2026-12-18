import unittest,numpy as np
from upright import *
class Test(unittest.TestCase):
 def test_runs(self):self.assertEqual(runs([1,1,0,1,1,1],3).tolist(),[False]*3+[True]*3)
 def test_tall(self):
  r=np.zeros((24,16),np.uint8);r[2:20,4]=87;v,c,_,_=parts(r);self.assertEqual(v.sum(),18);self.assertTrue(np.array_equal(c,v))
 def test_head(self):
  r=np.zeros((32,19),np.uint8);r[2:7,2:15]=87;r[7:27,8]=87;v,c,_,_=parts(r);self.assertFalse(v[4,8]);self.assertTrue(v[11,8]);self.assertEqual(v.sum(),c.sum())
 def test_short(self):
  r=np.full((8,2),87,np.uint8);self.assertFalse(parts(r)[0].any())
 def test_wide(self):self.assertFalse(parts(np.full((25,12),87,np.uint8))[0].any())
 def test_gap(self):self.assertFalse(runs([1,1,0,1,1],3).any())
 def test_empty(self):
  r=np.zeros((11,12),np.uint8);self.assertEqual(parts(r)[2],0)
 def test_base(self):
  a=np.array([[42,93,87,1]],np.uint8);z=np.zeros_like(a,bool);self.assertEqual(arms(a,z,z)['P'].tolist(),[[True,True,False,False]])
if __name__=='__main__':unittest.main()
