import unittest,numpy as np
from math_change import match,rect,visual
class Test(unittest.TestCase):
    def test_zero(self):self.assertEqual(match([],[]),{})
    def test_equal(self):self.assertEqual(match([[0,0,5,5]],[[0,0,5,5]]),{0:0})
    def test_half(self):self.assertEqual(match([[0,0,10,10]],[[5,0,10,10]]),{0:0})
    def test_weak(self):self.assertEqual(match([[0,0,10,10]],[[5.1,0,10,10]]),{})
    def test_unique(self):self.assertEqual(len(match([[0,0,10,10]]*2,[[0,0,10,10]])),1)
    def test_global_light(self):self.assertFalse(visual(np.full((40,40),18),[10,10,30,30])[0])
    def test_local_change(self):
        z=np.zeros((40,40));z[10:30,10:30]=12;self.assertTrue(visual(z,[10,10,30,30])[0])
    def test_border(self):self.assertFalse(visual(np.zeros((4,4)),[0,0,4,4])[0])
if __name__=='__main__':unittest.main()

