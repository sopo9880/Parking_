import unittest,numpy as np
from axis_math import *
class Tests(unittest.TestCase):
 def test_x(self):self.assertTrue(np.allclose(polygon([(0,0),(4,0),(4,1),(0,1)])[0],[1,0]))
 def test_y(self):self.assertTrue(np.allclose(polygon([(0,0),(1,0),(1,4),(0,4)])[0],[-1,0]))
 def test_45(self):
    p=np.array([[0,0],[5,0],[5,1],[0,1]]);q=p@np.array([[1,1],[-1,1]]);self.assertTrue(np.allclose(polygon(q)[0],[0,1]))
 def test_winding(self):
    p=np.array([[0,0],[5,2],[3,4],[-1,2]]);self.assertTrue(np.allclose(polygon(p)[0],polygon(p[::-1]+40)[0]))
 def test_square(self):self.assertEqual(pixels(np.ones((4,4)))[2],1)
 def test_wrap(self):self.assertAlmostEqual(angle(unit([1,0]),unit([-1,0])),90)
 def test_fit(self):
    f=np.zeros((2,19));f[:,14]=1;groups=[(f,np.array([[1,0],[1,0]])),(f[:1],np.array([[-1,0]]))];pr=fit(groups);self.assertTrue(np.allclose(pr[2],0));b=np.array([[1,4,3,7],[10,11,20,16]]);m,n=infer(b,f,pr);self.assertTrue(np.allclose(m['L'],[[1,0],[1,0]]))
if __name__=='__main__':unittest.main()
