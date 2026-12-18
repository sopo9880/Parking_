import unittest
from bet_math import *
class Geometry(unittest.TestCase):
 def test_zero(self):self.assertEqual(residual((5,5,15,15),(6,6,14,14)),0.)
 def test_axes(self):self.assertAlmostEqual(residual((4,8,14,28),(3,6,16,30)),.2)
 def test_quantile(self):self.assertEqual(quantile(list(range(19))),(17,18))
 def test_too_few(self):self.assertRaises(ValueError,quantile,list(range(8)))
 def test_border(self):self.assertEqual(envelope((0,1,4,8),.5,(6,9)),(0,0,6,9))
 def test_neighbor(self):self.assertTrue(point((0,0,2,2),(2,2)));self.assertFalse(point((0,0,2,2),(2.1,1)))
 def test_containment(self):
    for l in range(0,9):
       for r in range(12,21):
          p=(4,4,14,14);g=(l,5,r,11)
          for q in (0,.1,.3,.55):self.assertEqual(within(envelope(p,q,(30,30)),g),residual(p,g)<=q+1e-10)
 def test_never_shrinks(self):self.assertGreaterEqual(area(envelope((1,1,5,7),.1,(10,10))),24)
