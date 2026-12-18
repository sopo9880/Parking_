import unittest,numpy as np
from measures import metrics
class T(unittest.TestCase):
 def test_ind(self):self.assertEqual(metrics([2,1,2]),[.4,2/3,.5])
 def test_blank(self):self.assertEqual(metrics([0,0,0]),[0,0,0])
 def test_perfect(self):self.assertEqual(metrics([2,0,0]),[1,1,1])
 def test_negative(self):self.assertEqual(metrics([0,12,18]),[0,0,0])
 def test_intersect(self):
  q=np.array([0,1,2,3]);self.assertEqual(((q%2==1)&(q>=2)).tolist(),[False,False,False,True])
 def test_classes(self):self.assertEqual(np.isin([42,45,87,93,20],[42,87,93]).tolist(),[True,False,True,True,False])
 def test_void(self):
  a=np.array([11,2,3,3]);pred=np.array([1,1,1,0]);self.assertEqual(int(((pred==1)&(a!=11)&(a!=2)).sum()),1)
 def test_scale(self):self.assertAlmostEqual(metrics([12,3,9])[0],metrics([4,1,3])[0])
if __name__=='__main__':unittest.main()
