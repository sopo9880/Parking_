import unittest,numpy as np
from pavement import *
class T(unittest.TestCase):
 def test_center(self):self.assertEqual(rect([0,0,1,1],100,100),(30,30,70,70))
 def test_clip(self):self.assertEqual(rect([-.3,0,.45,1],100,100)[0],0)
 def test_mirror(self):
  r=np.zeros((10,20),'uint8');r[:,:10]=6;r[:,10:]=20;s,m=scores(r,[[0,0,.5,1]]);self.assertEqual((s[0],m[0]),(1,-1))
 def test_other(self):
  f,m=scores(np.full((10,10),11),[[0,0,1,1]]);self.assertEqual(f[0],0)
 def test_day(self):
  vals=np.array([[1,0],[1,4],[9,0],[15,0]]);seen=np.array([[1,0],[1,1],[1,1],[1,0]]);b,k=background(vals,seen,['a','a','b','c']);self.assertEqual(b.tolist(),[9,0]);self.assertEqual(k,1)
 def test_threshold(self):
  b,k=background(np.ones((3,1)),np.ones((3,1)),['a','a','a']);self.assertEqual(k,0)
 def test_ties(self):self.assertEqual(ranking(2,[3,0,1],np.ones(4)),[0,1])
 def test_none(self):self.assertEqual(ranking(0,[],[]),[])
if __name__=='__main__':unittest.main()

