import unittest,numpy as np
from layout import *
class Test(unittest.TestCase):
 def test_wide(self):
    im=np.zeros((10,20,3),np.uint8);q,g=fit(im,480);self.assertEqual(g,(20,10,0,120,480,240));self.assertEqual(q.shape,(480,480,3))
 def test_tall(self):
    q,g=fit(np.zeros((20,10,3),np.uint8),480);self.assertEqual(g,(10,20,120,0,240,480))
 def test_inverse(self):
    g=(20,10,0,120,480,240);a=recover([[480,120,960,360]],g,(480,0));np.testing.assert_allclose(a,[[0,0,20,10]])
 def test_padding(self):
    g=(20,10,0,120,480,240);a=recover([[0,0,10,10]],g,(0,0));self.assertEqual(a.shape,(0,4))
 def test_clip(self):
    g=(20,10,0,120,480,240);a=recover([[-1,119,22,150]],g,(0,0));np.testing.assert_allclose(a,[[0,0,22/24,30/24]])
 def test_neighbors(self):
    s=np.full((480,480,3),32,np.uint8);q=grid([s,None,None]);r=grid([s,s,s]);self.assertTrue(np.array_equal(q[:480,:480],r[:480,:480]));self.assertFalse(np.array_equal(q,r));self.assertTrue(np.all(r[480:,480:]==114))
 def test_empty(self):self.assertEqual(recover([],(20,10,0,120,480,240),(0,0)).shape,(0,4))
if __name__=='__main__':unittest.main()

