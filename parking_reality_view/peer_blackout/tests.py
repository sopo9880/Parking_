import unittest
from causal import last,vote,estimate
class Test(unittest.TestCase):
    def test_no_future(self):self.assertEqual(last({5:3,10:4},9),(5,3))
    def test_age(self):self.assertIsNone(last({5:3},11,5))
    def test_exact(self):self.assertEqual(last({5:3},10,5),(5,3))
    def test_empty(self):self.assertIsNone(last({},9))
    def test_conflict(self):self.assertEqual(vote(0,[1,0]),0);self.assertEqual(vote(1,[0,1]),1)
    def test_absent(self):self.assertEqual(vote(1,[]),1)
    def test_positive(self):self.assertEqual(vote(1,[0],True),1);self.assertEqual(vote(0,[1],True),1)
    def test_geometry(self):
        p=estimate(1,set(),{2:{0}},{0:[(2,0,'A')]},{2:2})
        self.assertEqual(p,{'H':[0],'S':[0],'A':[1],'C':[1],'N':[0]})
    def test_stale_unlinked(self):self.assertEqual(estimate(1,{0},{},{},{})['A'],[1])
    def test_two_cameras(self):
        p=estimate(1,{0},{2:{0},3:set()},{0:[(2,0,'A'),(3,0,'S')]},{2:2,3:2})
        self.assertEqual((p['A'],p['S']),([1],[0]))
if __name__=='__main__':unittest.main()
