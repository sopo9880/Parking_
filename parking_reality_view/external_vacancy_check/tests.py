import unittest,numpy as np
from geometry_check import inside,poly,pair
class Cases(unittest.TestCase):
    def test_inside(self):self.assertTrue(inside([0,0,3,3],[3,3]))
    def test_outside(self):self.assertFalse(inside([0,0,3,3],[4,1]))
    def test_whole(self):self.assertTrue(inside(None,[24,18]))
    def test_square(self):
        c,r=poly([0,0,10,0,10,10,0,10]);self.assertTrue(np.allclose(c,[5,5]));self.assertAlmostEqual(r,4.5)
    def test_flip(self):self.assertTrue(np.allclose(poly([0,10,10,10,10,0,0,0])[0],[5,5]))
    def test_line(self):self.assertIsNone(poly([0,0,1,1,2,2]))
    def test_injective(self):
        _,hit,n=pair([[5,5],[5.2,5]],None,[dict(category_id=0,segmentation=[[0,0,10,0,10,10,0,10]])])
        self.assertEqual((hit,n),({0:0},1))
    def test_unknown(self):self.assertEqual(pair([[0,0]],None,[]),({0},{},0))
if __name__=='__main__':unittest.main()
