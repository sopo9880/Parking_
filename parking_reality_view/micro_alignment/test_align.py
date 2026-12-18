import unittest
from align import *
from inspect_pair import inspect
class T(unittest.TestCase):
 def setUp(self):self.x=np.random.default_rng(12).integers(0,255,(112,148),np.uint8)
 def test_zero(self):self.assertEqual(decide(objective(self.x,self.x,True))['V'],(0,0))
 def test_sign(self):
    for d in [(1,0),(-1,0),(0,1),(0,-1)]:self.assertEqual(decide(objective(self.x,shift(self.x,*d),True))['V'],d)
 def test_flat(self):self.assertIsNone(decide(objective(self.x*0,self.x*0))['V'])
 def test_split(self):q=shift(self.x,1,0);q[:,74:]=shift(self.x,-1,0)[:,74:];self.assertIsNone(decide(objective(self.x,q))['V'])
 def test_repeated(self):self.assertEqual(inspect(self.x,self.x)['status'],'unresolved')
 def test_capped(self):s=objective(np.zeros_like(self.x),np.full_like(self.x,255));self.assertEqual(s.max(),20);self.assertEqual(s.min(),20)
 def test_restore(self):y=shift(shift(self.x,1,-1),-1,1);self.assertTrue(np.array_equal(self.x[4:-4,4:-4],y[4:-4,4:-4]))
if __name__=='__main__':unittest.main()

