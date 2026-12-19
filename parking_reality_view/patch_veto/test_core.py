import unittest
import numpy as np
from core import step,patch,match
from audit import maximum,geometry,scalar,tri
class Cases(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((64,100),np.uint8);self.b=self.a.copy();self.box=[5,5,25,25]
    def test_stable_appearance_new(self):
        arms,t=step([], [self.box], self.a,self.b);self.assertEqual(arms['P'],[]);self.assertEqual(t,[['new','static','static']])
    def test_stable_appearance_old(self):
        arms,_=step([self.box],[],self.a,self.b);self.assertEqual(arms['P'],[self.box])
    def test_move_pixels(self):
        self.b[5:25,5:25]=230;arms,_=step([],[self.box],self.a,self.b)
        self.assertEqual(arms['P'],[self.box]);self.assertFalse(arms['M']);self.assertFalse(arms['H'])
    def test_exposure_step(self):
        self.b[:]=60;arms,_=step([],[self.box],self.a,self.b);self.assertFalse(arms['P'])
    def test_invalid_unmodified(self):
        box=[1,1,2,2];arm,_=step([],[box],self.a,self.b);self.assertEqual(arm['P'],[box])
    def test_exact_boundary(self):
        a=self.a[:8,:8].copy();b=a.copy();bb=[0,0,8,8];b.flat[:12]=13;self.assertEqual(patch(a,b,bb,0),'static');b.flat[12]=13;self.assertEqual(patch(a,b,bb,0),'changed');b[:]=12;self.assertEqual(patch(a,b,bb,0),'static')
    def test_no_recursive_hold(self):
        arms,_=step([self.box],[],self.a,self.b);self.assertEqual(len(arms['P']),1)
        self.assertEqual(step([],[],self.b,self.b)[0]['P'],[])
    def test_matching(self):
        box=[10,5,30,25];old=[self.box,box];new=[box,self.box];self.assertEqual(sorted(match(old,new,.35)),[(0,1),(1,0)])
        self.assertEqual(maximum(old,new),2);self.assertEqual(maximum(old,[]),0)
    def test_split_not_real_car_count(self):
        self.assertEqual(geometry([[0,0,20,20]],[[0,0,10,20],[10,0,20,20]]),'split')
    def test_cancellation(self):
        s=tri([[2,0,1],[2,1,0]],[[1,1,1],[1,1,1]]);self.assertEqual((s['sum_equal'],s['joint'],s['false_change']),(2,0,1))
    def test_delay_can_move_errors(self):
        s=scalar([1,1,2,2],[1,2,2,2]);self.assertEqual((s['false_change'],s['delta_hit']),(1,0))
    def test_stable_matched_uses_current(self):
        new=[6,5,25,25];a,t=step([self.box],[new],self.a,self.b);self.assertTrue(all(v==[new] for v in a.values()));self.assertEqual(t,[])
if __name__=='__main__':unittest.main()
