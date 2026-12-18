import unittest
from shape_key import canonical,area,pick_control
class Shape(unittest.TestCase):
    def test_cycle(self):self.assertEqual(canonical([1,1,3,1,2,4]),canonical([3,1,2,4,1,1]))
    def test_reverse(self):self.assertEqual(canonical([1,1,3,1,2,4]),canonical([2,4,3,1,1,1]))
    def test_duplicate_end(self):self.assertEqual(canonical([1,1,3,1,2,4,1,1]),canonical([1,1,3,1,2,4]))
    def test_invalid(self):self.assertIsNone(canonical([0,1,2,3]))
    def test_area(self):self.assertEqual(area(canonical([0,0,2,0,2,4,0,4])),8)
    def test_no_control(self):self.assertIsNone(pick_control(canonical([0,0,2,0,0,3]),[],str))
    def test_similar_area(self):
        a=canonical([0,0,4,0,0,4]);b=canonical([0,0,2,0,0,8]);c=canonical([0,0,2,0,0,2]);self.assertEqual(pick_control(a,[c,b],str),b)
    def test_rounding(self):self.assertEqual(canonical([0,0,2.00001,0,1,1]),canonical([0,0,2,0,1,1]))
if __name__=='__main__':unittest.main()

