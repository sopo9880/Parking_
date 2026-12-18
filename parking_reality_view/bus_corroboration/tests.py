import unittest
from corroborate import *
class T(unittest.TestCase):
 def test_past(self):
  b=(0,0,10,10);self.assertFalse(novel(b,[[b]]*31));self.assertTrue(novel(b,[[b]]*30))
 def test_per_image(self):
  b=(0,0,10,10);self.assertTrue(novel(b,[[b]*60]))
 def test_touch(self):self.assertEqual(iou([0,0,1,1],[1,0,2,1]),0)
 def test_half(self):self.assertEqual(iou([0,0,2,1],[0,0,1,1]),.5)
 def test_votes(self):self.assertEqual(tally([[1,0],[1,0],[0,1]],2).tolist(),[True,False])
 def test_shift(self):
  v=np.array([[1,0,0],[1,0,0],[1,0,0]],bool);self.assertEqual(sum(shifted(v,1)),0);self.assertTrue(shifted(v,0)[0])
 def test_stats(self):self.assertEqual(stats([1,0,1,0],[0,0,1,1]),{'tp':1,'fp':1,'tn':1,'fn':1})
 def test_f1(self):self.assertEqual(f1(dict(tp=0,fp=0,fn=0)),0)
if __name__=='__main__':unittest.main()

