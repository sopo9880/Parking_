import unittest,numpy as np
from timing import *
class T(unittest.TestCase):
 def test_gap(self):
    r=np.array([[1,8,f,1,2,5,3]for f in [1,7,40,46]]);q,g=fragments(r);self.assertEqual(len(q),2);self.assertEqual(len(set(g.values())),1)
 def test_filter_short(self):self.assertEqual(fragments(np.array([[1,3,1,2,2,2,4]]))[0],[])
 def test_bins(self):self.assertEqual([binno(x)for x in [.1,2,2.01,11.999,12]],[0,0,1,5,5])
 def test_strict(self):self.assertEqual(candidates((1,1,20),[(2,1,19),(3,2,20),(4,2,8),(5,2,7)]),[(4,2,12)])
 def test_events(self):
    rec=[(0,1,0,8),(1,4,5,8),(2,2,3,5)];a,b=events(rec,(1,2,3),0,10);self.assertEqual(a,[(2,2,3)]);self.assertEqual(len(b),2)
 def test_nearest(self):
    a=[(8,1,20)];b=[(2,2,15),(3,3,18.4)];z=infer(a,b,{},0)[0][2];self.assertEqual(z['N'],3);self.assertIsNone(z['E'])
 def test_reuse(self):
    z=infer([(7,1,15),(8,1,16)],[(2,2,13)],{},0);self.assertEqual([k[2]['N']for k in z],[2,None])
 def test_reject_ties(self):
    m={(2,1,0):2.,(3,1,0):2.};z=infer([(7,1,20)],[(1,2,19),(2,3,19.5)],m,0)[0][2];self.assertEqual(z['E'],2);self.assertIsNone(z['U'])
 def test_rare(self):
    a=[(1,1,20)];b=[(2,2,19),(3,2,17)];self.assertIsNone(infer(a,b,{},0)[0][2]['H'])
 def test_shift(self):
    a=[(1,1,20)];b=[(2,2,19)];self.assertEqual(sum(hist(a,b,0,270).values()),1);self.assertEqual(sum(hist(a,b,0,270,31).values()),0)
 def test_f1(self):self.assertAlmostEqual(metrics(dict(tp=2,pred=4,pos=6))['f1'],.4)
if __name__=='__main__':unittest.main()
