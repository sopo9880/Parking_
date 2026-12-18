import unittest
import numpy as np
from codec import pack,unpack,choose,quality,boundary
from check_decoder import alternate
class Wire(unittest.TestCase):
    def test_independent(self):
        rng=np.random.default_rng(421)
        for h,w in ((1,1),(1,53),(7,5),(22,22),(81,13),(360,501)):
            m=(rng.random((h,w))>.41).astype('u1')
            for k in (8,16,20):
                for kind in 'BGHVL':
                    p=pack(m,kind,k,(23,47));x,y,q=unpack(p,k);self.assertEqual((x,y),(23,47))
                    np.testing.assert_array_equal(q,alternate(p,k))
                    if kind=='L':np.testing.assert_array_equal(q,m)
                    elif kind!='B':self.assertEqual(len(p),12+k*k//8)
    def test_missing_rows(self):
        m=np.zeros((31,41),'u1');m[5:11,3:39]=1
        for k in 'GHV':self.assertLess(quality(np.ones_like(m),unpack(pack(m,k))[2]),.6)
    def test_boxes(self):
        for dim in ((1,1),(25,56)):
            m=np.ones(dim,'u1')
            for t in 'BGHVL':self.assertEqual(quality(m,unpack(pack(m,t))[2]),1)
    def test_invalid(self):
        with self.assertRaises(ValueError):unpack(b'')
        with self.assertRaises(ValueError):unpack(pack(np.ones((3,4),'u1'),'G')[:-1])
    def test_selection(self):
        m=np.eye(22,dtype='u1');a,p,q=choose(m)
        self.assertEqual(quality(m,unpack(p)[2]),max(q.values()))
    def test_boundary(self):
        m=np.ones((30,30),'u1');self.assertEqual(boundary(m,m),1)
        self.assertEqual(boundary(m,np.zeros_like(m)),0)
if __name__=='__main__':unittest.main()
