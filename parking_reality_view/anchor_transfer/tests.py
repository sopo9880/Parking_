import unittest,numpy as np
from transfer import xy,transform,choose,propose
class Tests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0,0],[1,0],[0,1],[.25,.2],[1.3,1.3]],float);self.y=self.x+[2,3];self.s=[(0,0),(1,1),(2,2)]
    def test_centers(self):self.assertTrue(np.allclose(xy([[0,0,1,1]]),[[.5,.5]]))
    def test_invalid(self):self.assertRaises(ValueError,xy,[[0,0,0,1]])
    def test_inner(self):self.assertEqual(propose(self.x,self.y,self.s,'L'),[(3,3)])
    def test_outer(self):self.assertEqual(propose(self.x,self.y,self.s,'A'),[(3,3),(4,4)])
    def test_shift(self):self.assertEqual(propose(self.x,self.y,self.s,'T'),[(3,3),(4,4)])
    def test_few(self):self.assertFalse(propose(self.x,self.y,self.s[:2],'L'))
    def test_line(self):self.assertTrue(np.isnan(transform([[0,0],[1,0],[2,0]],self.y[:3],self.x,'A')).all())
    def test_bad_support(self):self.assertRaises(ValueError,propose,self.x,self.y,[(0,0),(0,1),(2,2)],'L')
    def test_tie(self):self.assertEqual(choose(np.array([[.5,0.]]),np.array([0,1]),np.array([[0.,0],[1,0]])),{})
    def test_duplicate(self):self.assertEqual(choose(np.array([[0.,0.]]),np.array([0,1]),np.array([[0.,0],[0,0]])),{})
if __name__=='__main__':unittest.main()
