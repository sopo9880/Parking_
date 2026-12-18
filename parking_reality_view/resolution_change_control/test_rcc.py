import unittest
from change import *
from rcc_stats import tally
class Test(unittest.TestCase):
 def test_static(self):self.assertEqual(changes([2,2],[5,5],[False,True])['X'],[0])
 def test_shift(self):
    d=changes([2,2],[5,5],[False,True]);self.assertEqual(d['P'],[3]);self.assertEqual(drift(d),[-3,3])
 def test_high(self):self.assertEqual(changes([4,4],[2,3],[True,True])['X'],[1])
 def test_low(self):self.assertEqual(changes([4,2],[5,5],[False,False])['X'],[-2])
 def test_one(self):self.assertEqual(drift(changes([5],[4],[True])),[0,0])
 def test_path(self):
    d=changes([1,2,3],[4,8,11],[False,True,True]);self.assertEqual([i+j for i,j in zip(d['scene'],d['shift'])],d['P'])
 def test_truth(self):
    t=tally(changes([1,1,3],[2,2,5],[False,True,False]),[1,1,3]);self.assertEqual(t['X']['sign_ok'],1);self.assertEqual(t['X']['false'],0)
if __name__=='__main__':unittest.main()
