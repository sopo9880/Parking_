import unittest
from mdg import *
class Guard(unittest.TestCase):
 def case(self):return np.array([[1,1,8,8],[1,1,8,8]],float),np.zeros((2,10,10),bool),[.9,.7]
 def test_duplicate(self):
    b,m,c=self.case();m[:,1:8,1:8]=1;k,e,_=decide(b,m,c);self.assertEqual(k['B'],[0]);self.assertEqual(k['M'],[0]);self.assertEqual(e['M'],[[1,0]])
 def test_separate_masks(self):
    b,m,c=self.case();m[0,1:3,1:8]=1;m[1,6:8,1:8]=1;k,_,_=decide(b,m,c);self.assertEqual(k['B'],[0]);self.assertEqual(k['M'],[0,1])
 def test_tiny_nested(self):
    b,m,c=self.case();m[0,1:8,1:8]=1;m[1,2:4,2:4]=1;k,_,_=decide(b,m,c);self.assertEqual(k['M'],[0,1])
 def test_zero(self):
    b,m,c=self.case();k,_,_=decide(b,m,c);self.assertEqual(k['M'],[0,1]);self.assertEqual(k['Q'],[0,1])
 def test_empty(self):
    k,_,_=decide([],np.zeros((0,10,10),bool),[]);self.assertEqual(k['M'],[])
 def test_tie(self):
    b,m,c=self.case();m[:,1:8,1:8]=1;k,e,_=decide(b,m,[.4,.4]);self.assertEqual(k['M'],[0]);self.assertEqual(k['Q'],[1])
 def test_geometry(self):self.assertAlmostEqual(ious([[0,0,3,3],[1,0,4,3]])[0,1],.5)
if __name__=='__main__':unittest.main()
