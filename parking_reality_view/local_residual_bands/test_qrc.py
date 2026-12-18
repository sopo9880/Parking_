import unittest,math,numpy as np
from local_bands import *
class Tests(unittest.TestCase):
    def test_rank(self):self.assertEqual(ranks(90),(0,89));self.assertEqual(ranks(875),(13,861))
    def test_singleton(self):self.assertEqual(bounds(2,0,0),[2,2,0])
    def test_fallback(self):self.assertEqual(bounds(0,.3,.6),[0,0,1])
    def test_floor(self):self.assertEqual(bounds(0,-3,-1),[0,0,0])
    def test_transform(self):self.assertTrue(np.allclose(xval(3,4,1),(math.log(4),.5,-1)))
    def test_balance_stable(self):
        rows=[(str(i//50),2,2,2,2) for i in range(250)];m=Model(rows,0);n=m.neighbors(2,2,2)
        self.assertTrue(np.array_equal(n['L'],range(90)));self.assertTrue(np.array_equal(n['N'],range(90)));self.assertTrue(np.array_equal(n['K'],[i for i in range(250) if i%50<18]));self.assertEqual(m.bands(2,2,2)['K'],[2,2,0])
if __name__=='__main__':unittest.main()
