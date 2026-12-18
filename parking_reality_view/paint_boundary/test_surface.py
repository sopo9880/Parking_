import unittest
import numpy as np
from surface import *
class Surface(unittest.TestCase):
    def test_uniform(self):
        a=np.full((80,100),50,np.uint8);self.assertFalse(select(score(a)).any())
    def test_stripe(self):
        a=np.full((100,140),60,np.uint8);a[48:51,24:115]=220;v=score(a)
        self.assertGreater(np.median(v[49,40:100]),100);self.assertEqual(float(v[29,60]),0)
    def test_budget(self):
        a=np.ones((100,100));v=select(a);self.assertEqual(int(v.sum()),100);self.assertTrue(v[0].all())
    def test_two_insufficient(self):
        a=np.zeros((100,100));a[50,50]=30;s=[a]*8;vir=[np.ones_like(a,bool) for _ in range(8)]
        for v in vir[:2]:v[50,50]=False
        p,n=maps(s,vir);self.assertEqual(int(p[2].sum()),0);vir[2][50,50]=False;self.assertEqual(int(maps(s,vir)[0][2].sum()),1)
    def test_distance(self):
        a=np.zeros((13,15),np.uint8);b=a.copy();a[4,5]=1;b[7,5]=1
        self.assertEqual(measure(a,b,np.ones_like(a,bool)),[1,1,1,1]);b[7,5]=0;b[7,6]=1;self.assertEqual(measure(a,b,np.ones_like(a,bool)),[1,0,1,0])
    def test_empty(self):
        a=np.zeros((11,13),np.uint8);self.assertEqual(measure(a,a,a==0),[0,0,0,0])
if __name__=='__main__':unittest.main()

