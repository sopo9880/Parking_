import unittest,itertools
from uea_math import *
class Geometry(unittest.TestCase):
 def test_empty(self):self.assertEqual(maxcard([]),0);self.assertEqual(maxcard([[],[]]),0)
 def test_contested(self):self.assertEqual(maxcard([[0],[0],[0]]),1)
 def test_augment(self):self.assertEqual(maxcard([[0,1],[0]]),2)
 def test_disjoint(self):self.assertEqual(maxcard([[1],[3],[5]]),3)
 def test_exhaustive(self):
    for bits in range(512):
       e=[[c for c in range(3)if bits&(1<<(3*r+c))]for r in range(3)]
       best=max(sum(c in e[r]for r,c in enumerate(v)) for v in itertools.permutations(range(3)))
       self.assertEqual(maxcard(e),best)
 def test_wrap(self):self.assertEqual(wrap(60,10,100),10);self.assertEqual(wrap(11,10,100),61)
 def test_double_offset(self):
    for k in range(32):self.assertEqual(wrap(wrap(k,0,32),0,32),k)
if __name__=='__main__':unittest.main()
