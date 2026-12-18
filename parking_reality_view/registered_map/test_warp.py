import unittest,numpy as np
from warp import *
class Check(unittest.TestCase):
 def test_identity(self):
    p=np.array([[0,0],[127,71]]);np.testing.assert_allclose(togrid(E,p),p)
 def test_shift(self):
    m=E.copy();m[:,2]=10,-5;np.testing.assert_allclose(togrid(m,[[0,0]]),[[2,-1]])
 def test_chain(self):
    p=np.array([[45.,22.],[500.,20.]]);a=planted(0);b=planted(1);np.testing.assert_allclose(apply(comp(a,b),p),apply(b,apply(a,p)))
 def test_inverse(self):
    m=planted(1);np.testing.assert_allclose(comp(m,invert(m)),E,atol=1e-10)
 def test_gate(self):
    self.assertTrue(same(E,E));self.assertFalse(same(None,E));m=E.copy();m[0,2]=2.1;self.assertFalse(same(E,m))
 def test_broken(self):
    a=np.arange(360*640).reshape(360,640).astype(np.uint8);v=views(a,0);np.testing.assert_array_equal(v['broken'][:180,:320],a[180:,320:]);np.testing.assert_array_equal(v['broken'][:180,320:],a[:180,320:])
if __name__=='__main__':unittest.main()

