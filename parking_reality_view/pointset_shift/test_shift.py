import unittest,numpy as np
from shift_math import *
def cloud():return np.array([[1.,1],[81,4],[39,31],[88,55],[6,94],[51,87],[99,18],[39,112]])
class Verify(unittest.TestCase):
 def test_offset(self):
    a=cloud();u=np.array([21.,-13.]);np.testing.assert_allclose(estimate(a,a+u)[3],u)
 def test_missing(self):
    a=cloud();u=np.array([4.,-8.]);np.testing.assert_allclose(estimate(a[:-1],a[1:]+u)[3],u)
 def test_mixed(self):
    a=cloud();b=a.copy()+[4.,3.];b[-2:]+=[13,9];np.testing.assert_allclose(estimate(a,b)[3],[4,3])
 def test_empty(self):
    z=estimate([],cloud());self.assertTrue(np.isnan(z[3]).all());np.testing.assert_allclose(z[0],0)
 def test_collinear(self):
    a=np.column_stack((np.arange(10)*8,np.zeros(10)));self.assertTrue(np.isnan(estimate(a,a+3)[3]).all())
 def test_confounding(self):
    a=cloud();u=np.array([10.,-13.]);camera_pan=a+u;all_cars_move=a+u
    np.testing.assert_array_equal(camera_pan,all_cars_move);np.testing.assert_array_equal(estimate(a,camera_pan),estimate(a,all_cars_move));self.assertGreater(np.linalg.norm(estimate(a,all_cars_move)[3]),2)
 def test_perm(self):
    a=cloud();np.testing.assert_allclose(estimate(a,a+2)[3],estimate(a[::-1],(a+2)[[5,1,0,3,4,7,6,2]])[3])
if __name__=='__main__':unittest.main()

