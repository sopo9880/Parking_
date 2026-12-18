import unittest
from road import *
class T(unittest.TestCase):
 def test_bridge(self):
  a=np.zeros((100,60),np.uint8);a[40:95,26:32]=6;a[60:70,26:32]=20;d=arms(a);self.assertTrue(d['B'][45,29]);self.assertFalse(d['S'][45,29]);self.assertFalse(d['B'][64,29]);self.assertTrue(d['B'][93,29])
 def test_noseed(self):
  a=np.zeros((100,60),np.uint8);a[20:60,20:32]=6;self.assertFalse(arms(a)['B'].any())
 def test_seednotvehicle(self):
  a=np.zeros((100,100),np.uint8);a[10:60,45:55]=6;a[60:100,45:55]=20;self.assertFalse(arms(a)['B'].any())
 def test_mirror(self):
  a=np.zeros((100,100),np.uint8);a[60:95,39:42]=6;a[73:76,39:42]=20;d=arms(a);self.assertTrue(d['B'][68,40]);self.assertFalse(d['I'][68,40])
 def test_void(self):
  x=np.array([[3,4,11,8]],dtype='uint8');self.assertEqual(confusion(np.ones_like(x,bool),x),[1,2,0])
 def test_scores(self):self.assertIsNone(jacc([0,0,0]));self.assertEqual(jacc([2,1,1]),.5)
 def test_eight(self):
  r=np.eye(100,dtype=bool);r[50:95,48:52]=True;self.assertTrue(visible(r,np.zeros_like(r))[0,0])
 def test_edges(self):
  s=seed(np.ones((100,100),bool));self.assertEqual(s.sum(),240);self.assertTrue(s[90,35]);self.assertFalse(s[98,35]);self.assertFalse(s[90,65])
if __name__=='__main__':unittest.main()

