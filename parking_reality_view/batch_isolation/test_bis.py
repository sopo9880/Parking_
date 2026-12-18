import unittest
from bis_match import matches,stability
class Test(unittest.TestCase):
 def test_equal(self):self.assertEqual(stability([[0,0,10,10]],[[0,0,10,10]])['paired'],1)
 def test_shift(self):self.assertEqual(stability([[0,0,10,10]],[[5,0,15,10]])['paired'],0)
 def test_duplicate(self):self.assertEqual(len(matches([[0,0,10,10]]*2,[[0,0,10,10]],.5)),1)
 def test_empty(self):self.assertEqual(matches([],[],.75),{})
 def test_threshold(self):self.assertEqual(len(matches([[0,0,2,1]],[[0,0,1,1]],.5)),1)
 def test_reorder(self):
    a=[[0,0,4,4],[8,8,9,9]];self.assertEqual(stability(a,a[::-1])['paired'],2)
 def test_count(self):
    self.assertEqual(stability([],[[0,0,1,1]])['count_changed'],1);self.assertEqual(stability([[0,0,1,1]],[[3,3,4,4]])['count_changed'],0)
if __name__=='__main__':unittest.main()

