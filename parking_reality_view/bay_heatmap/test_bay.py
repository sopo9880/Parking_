import unittest,numpy as np
from math_bay import *
class T(unittest.TestCase):
 def test_empty(self):
    self.assertEqual(peaks(np.zeros((R,C)),.15,3).shape,(0,2));self.assertEqual(matches(np.empty((0,2)),np.empty((0,4))),[])
 def test_lattice(self):
    np.testing.assert_allclose(grid([[5,5]],(720,1280)),[[0,0]])
    np.testing.assert_array_equal(zone_mask(np.array([[0,0],[10,10]]),[0,0,15,15],(720,1280)),[True,False])
 def test_label(self):
    a=label((None,[dict(segmentation=[[10,10,30,10,30,30,10,30]],category_id=0)]),(720,1280));np.testing.assert_allclose(a,[[1.5,1.5,.9,0]])
 def test_cardinality(self):
    a=np.array([[1,0],[0,0]]);t=np.array([[0,0,1,0],[2,0,1,0]]);self.assertEqual(set(matches(a,t)),{(1,0),(0,1)})
 def test_peak_debounce(self):
    d=np.zeros((R,C));d[0,0]=9;d[0,2]=8;d[0,9]=5;self.assertEqual(peaks(d,.5,3).tolist(),[[0,0],[9,0]])
 def test_degenerate(self):
    u=heat([[0,0],[-10,-10],[24,18]]);self.assertTrue(np.isfinite(norm(u)).all());self.assertEqual(heat([]).sum(),0)
 def test_ties(self):
    self.assertEqual(metrics(0,0,0),[0,0,0]);self.assertEqual(metrics(1,2,2),[.5,.5,.5])
if __name__=='__main__':unittest.main()

