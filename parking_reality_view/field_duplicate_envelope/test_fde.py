import unittest
from fde_stats import interval
class Range(unittest.TestCase):
 def test_point(self):
    t=interval([[2,1,3]],[[2,1,3]],[[2,1,3]]);self.assertEqual((t['joint'],t['inside'],t['width']),(1,3,0))
 def test_above(self):
    t=interval([[3,4,3]],[[1,4,3]],[[2,4,3]]);self.assertEqual((t['above'],t['joint'],t['inside']),(1,0,2))
 def test_below(self):
    t=interval([[0,3,3]],[[1,3,3]],[[4,3,4]]);self.assertEqual((t['below'],t['nonzero'],t['width']),(1,2,4))
 def test_boundaries(self):
    t=interval([[3,4,5]],[[3,1,4]],[[4,4,5]]);self.assertEqual((t['joint'],t['inside']),(1,3))
 def test_not_simultaneous(self):
    t=interval([[1,2,1],[2,1,1]],[[1,1,1],[1,1,1]],[[1,1,1],[1,1,1]]);self.assertEqual((t['joint'],t['inside']),(0,4))
 def test_reversed(self):self.assertRaises(AssertionError,interval,[[1,2,1]],[[2,2,1]],[[1,2,1]])
 def test_different_panel_count(self):self.assertRaises(AssertionError,interval,[[1,1]],[[1,1]],[[1,1]])
if __name__=='__main__':unittest.main()
