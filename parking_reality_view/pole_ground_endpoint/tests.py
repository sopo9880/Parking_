import unittest,numpy as np
from endpoints import *
class T(unittest.TestCase):
 def test_line(self):
  a=np.zeros((40,40),bool);a[4:24,10]=1;self.assertEqual(tips(a),[(10,23)])
 def test_bottom(self):
  a=np.zeros((40,40),bool);a[4:36,9]=1;self.assertEqual(tips(a),[])
 def test_wide(self):
  a=np.zeros((40,40),bool);a[7:15,10:30]=1;self.assertFalse(tips(a))
 def test_ground(self):
  a=np.zeros((30,50),np.uint8);a[11:14,7:14]=3;self.assertEqual(category(a,10,10),'pos')
 def test_void(self):
  a=np.full((30,50),11,np.uint8);self.assertEqual(category(a,9,12),'unknown')
 def test_quota(self):
  a=np.zeros((40,50),bool);a[11:17,7:14]=1;p=[(10,10),(13,20)];r=choose(p,a);self.assertEqual(r['G'],[0]);self.assertEqual(r['Y'],[1]);self.assertEqual(len(r['M']),1)
 def test_limit(self):self.assertEqual(pair([(0,0)],[(6,0)]),{0:0});self.assertEqual(pair([(0,0)],[(6,1)]),{})
 def test_uniq(self):self.assertEqual(len(pair([(0,0),(2,0)],[(1,0)])),1)
if __name__=='__main__':unittest.main()
