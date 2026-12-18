import unittest
from transfer import *
class Test(unittest.TestCase):
 def test_center(self):self.assertEqual(centre([1,2,5,8]),[3,5])
 def test_mid(self):self.assertEqual(midpoint([1,2],[3,4]),[2,3])
 def test_absent(self):self.assertIsNone(midpoint([1,2],None));self.assertEqual(classify(None,0),'absent')
 def test_multi(self):self.assertEqual(classify([1,0,1],0),'multi')
 def test_inside(self):self.assertEqual(classify([1,0],0),'own')
 def test_wrong(self):self.assertEqual(classify([0,1],0),'other')
 def test_outside(self):self.assertEqual(classify([0,0],0),'outside')
if __name__=='__main__':unittest.main()
