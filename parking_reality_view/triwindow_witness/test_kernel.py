import unittest
import numpy as np
from kernel import *
def q(l,t,r,b,score=.9):return [l,t,r,b,score,3]
class Tests(unittest.TestCase):
    def test_no_double_credit(self):
        r=q(5,5,15,15); p=q(0,0,19,19); self.assertFalse(distinct(r,[p],[r],[r],[(0,0)])['pair'])
    def test_separate(self):
        r=q(7,7,15,15);p=q(0,0,26,26)
        self.assertTrue(distinct(r,[p],[r,p],[r],[(0,0)])['pair'])
    def test_mismatched(self):
        r=q(7,7,15,15);p=q(0,0,26,26)
        self.assertFalse(distinct(r,[p],[r,p],[p],[(1,0)])['pair'])
    def test_nms(self):
        l=q(45,4,60,13); r=q(15,4,30,13)
        self.assertEqual(len(zoom_merge([l],[r],90)),1)
    def test_veto(self):
        r=q(0,0,16,15);w,l,p=fuse([r],[r],[r]);self.assertEqual((len(w),len(l),len(p)),(1,1,1))
    def test_partial(self):
        r=q(2,2,10,10);p=q(20,20,25,25);w,l,_=fuse([], [r,p],[p]);self.assertEqual((len(w),len(l)),(1,2))
    def test_blank(self):self.assertEqual(fuse([],[],[])[0].shape,(0,6))
    def test_edge(self):self.assertEqual(len(zoom_merge([q(59,3,60,14)],[],90)),0)

