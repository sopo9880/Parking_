import unittest,numpy as np
from mirror import flip,combine,match
class Test(unittest.TestCase):
 def test_flip(self):self.assertTrue(np.array_equal(flip([[3,9,10,20]],30),[[20,9,27,20]]))
 def test_twice(self):
    x=np.array([[0,0,9,4],[2,1,6,9]],float);self.assertTrue(np.array_equal(flip(flip(x,10),10),x))
 def test_empty(self):self.assertEqual(flip([],25).shape,(0,4))
 def test_both(self):
    a=[[0,0,10,10]];u,i=combine(a,a);self.assertTrue(np.array_equal(i,a));self.assertTrue(np.array_equal(u,a))
 def test_new(self):
    u,i=combine([[0,0,10,10]],[[20,2,22,4]]);self.assertEqual((len(u),len(i)),(2,0))
 def test_one(self):self.assertEqual(len(match([[0,0,8,8]]*2,[[0,0,8,8]])),1)
 def test_edge(self):self.assertEqual(match([[0,0,1,1]],[[0,0,2,1]]),{0:0})
if __name__=='__main__':unittest.main()
