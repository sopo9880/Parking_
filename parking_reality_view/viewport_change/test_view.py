import unittest
from view import *
class TestView(unittest.TestCase):
 def test_bounds(self):self.assertEqual(windows(100,0),(0,20,80));self.assertEqual(windows(100,1),(20,0,80))
 def test_static(self):a=np.array([10,30,45,79]);b=np.array([10,25,59,65,70]);self.assertEqual(common(a,b,80,20),0);self.assertEqual(len(b)-len(a),1)
 def test_edge(self):self.assertEqual(common(np.array([20,79]),np.array([0,59,60]),80,20),0)
 def test_direction(self):a=np.array([2,19,22]);b=np.array([0,1]);self.assertEqual(common(a,b,80,20),-common(b,a,80,-20))
 def test_match_loop(self):
    rng=np.random.default_rng(9)
    for dx in (-37,-2,0,2,37):
        a,b=[rng.uniform(0,120,90) for _ in range(2)];self.assertEqual(common(a,b,120,dx),ref_common(a,b,120,dx))
 def test_blank(self):a=np.full((120,200,3),92,np.uint8);self.assertIsNone(estimate(a,a))
 def test_textured(self):im=np.random.default_rng(2).integers(0,255,(300,500,3),np.uint8);self.assertAlmostEqual(estimate(im[:,:400],im[:,100:]),100,delta=2)
if __name__=='__main__':unittest.main()

