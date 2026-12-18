import unittest
from events import *
class T(unittest.TestCase):
 def test_empty(self):self.assertEqual(match([],[]),[])
 def test_duplicates(self):a=np.array([[0,0,5,5]]*2);self.assertEqual(len(match(a,a[:1])),1)
 def test_match(self):x=np.array([[0,0,10,10],[30,0,40,10]]);self.assertEqual(match(x,x[::-1]),[(0,1),(1,0)])
 def test_veto(self):h=np.eye(64);self.assertTrue(veto((h[0],[100.,120.]),(h[1],np.array([120.,120.]))));self.assertFalse(veto((h[0],np.array([100,120.])),(h[1],np.array([102.,121.]))))
 def test_nosample(self):im=np.zeros((10,10,3),np.uint8);self.assertIsNone(color(im,[1,1,2,2]));self.assertFalse(veto(None,None))
 def test_conserve(self):a=np.array([[0,0,4,4],[10,0,14,4]]);b=np.array([[0,0,4,4]]);pa,pb=unmatched(a,b,[(0,0)]);self.assertEqual((len(pa),len(pb)),(1,0))
 def test_norm(self):im=np.full((40,40,3),64,np.uint8);v=color(im,[1,1,30,30]);self.assertAlmostEqual(v[0]@v[0],1.);self.assertFalse(veto(v,v))
if __name__=='__main__':unittest.main()

