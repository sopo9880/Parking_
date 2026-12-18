import unittest,math
from bands import *
class T(unittest.TestCase):
 def test_small(self):
    self.assertTrue(math.isinf(quant([3]*20)));self.assertEqual(quant([3]*29),3)
 def test_rank(self):
    self.assertEqual(quant(list(range(59))),57)
 def test_edge(self):
    self.assertEqual(interval('F',0,8,{'F':3}),(0,3));self.assertEqual(interval('E',7,1,{}),(7,7))
 def test_int(self):
    self.assertEqual(interval('F',7,1,{'F':2.001}),(5,9));self.assertEqual(interval('F',7,1,{'F':1.999}),(6,8))
 def test_agreement(self):
    self.assertEqual(weight('D',3,3),weight('S',3,3));self.assertGreater(weight('D',3,1),weight('S',3,1))
 def test_worst(self):
    rows=[('x',3,2,7)]*50+[('y',3,2,5)]*50;q=scales(rows);self.assertGreaterEqual(q['W'],q['D'])
if __name__=='__main__':unittest.main()

