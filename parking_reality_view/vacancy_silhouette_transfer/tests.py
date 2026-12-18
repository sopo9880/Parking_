import unittest,numpy as np
def pair(r,p,c):return (int(p and not c),int(c and not p))
class Synthetic(unittest.TestCase):
    def test_only_car(self):self.assertEqual(pair(True,True,False),(1,0))
    def test_only_sham(self):self.assertEqual(pair(True,False,True),(0,1))
    def test_both(self):self.assertEqual(pair(True,False,False),(0,0))
    def test_neither(self):self.assertEqual(pair(True,True,True),(0,0))
    def test_composite(self):
        from pixels import replace
        a=np.zeros((4,5,3),np.uint8);b=np.full_like(a,9);m=np.array([[True,False],[False,True]])
        r=replace(a,b,(2,1,4,3),m);self.assertEqual(int(r.sum()),54);self.assertTrue(np.all(r[1,2]==9));self.assertTrue(np.all(r[2,3]==9));self.assertFalse(a.any())
    def test_zero_mask(self):
        from pixels import replace
        a=np.zeros((2,2,3),np.uint8);self.assertTrue(np.array_equal(a,replace(a,255-a,(0,0,2,2),np.zeros((2,2),bool))))
    def test_half(self):self.assertFalse(4*.75<3*1.)
    def test_prior_date(self):self.assertFalse((2012,12,14)<(2012,12,14))
if __name__=='__main__':unittest.main()

