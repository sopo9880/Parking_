"""Synthetic controls specific to the public two-camera follow-up."""
from collections import Counter
import unittest
import numpy as np

from data import pack
from bridge import flag_nearby
from bridge_score import calculate, verify, selected, block_ci, passes


class Fusion(unittest.TestCase):
    def test_mixed_support(self):
        self.assertEqual(flag_nearby([]),[])
        self.assertEqual(flag_nearby([[1,2,11,12]]),[])
        self.assertEqual(flag_nearby([[0,0,10,10],[9,0,19,10],[18.1,0,28.1,10]]),[0,1])
        self.assertEqual(flag_nearby([[0,0,10,10],[4,4,5,5]]),[0,1])
        self.assertRaises(ValueError,flag_nearby,[[0,0,0,5]])

    def test_conditional_replacement(self):
        v = dict(H=[1,2,3],E=[4,5,6],near=[1,2])
        self.assertEqual(selected(v),dict(H=[1,2,3],M=[1,5,6],E=[4,5,6]))

    def test_fuzz_match_and_leak(self):
        rng = np.random.default_rng(33157)
        checks = 0
        for i in range(128):
            boxes, known, low, high = [], [], [], []
            for _ in range(i%11):
                x,y = rng.integers(0,30,2).tolist()
                w,h = rng.integers(6,17,2).tolist()
                r,t = x+w,y+h
                boxes.append([x,y,r,t])
                val = np.zeros((50,50),np.uint8)
                val[y:t,x:r]=1
                low.append(pack(np.roll(val,3,axis=1)))
                high.append(pack(val) if rng.random()>.08 else pack(np.zeros_like(val)))
                if rng.random()<.92:
                    known.append(dict(bbox=[x,y,w,h],segmentation=[[x,y,r,y,r,t,x,t]]))
            output=dict(boxes=boxes,H=low,E=high,near=flag_nearby(boxes))
            args=(output,known,[0,0,35,41],(50,50))
            result,_,n = calculate(*args)
            checks+=verify(*args,result,n)
        self.assertEqual(checks,128*3*16)

    def test_stability_gate(self):
        def cell(n):
            return Counter(tp50=9,tp75=n,pred=10,gt=10,pairs=10,pair75=n,small=1,small75=0,
                           anchors=9,fixed_iou_1e6=0,directed=3,leak5=0)
        b = [dict(H=cell(4),E=cell(6),M=cell(5)) for _ in range(3)]
        ci = block_ci(b,'E')
        self.assertTrue(passes(b[0],ci))
        self.assertFalse(passes({'H':cell(4),'E':cell(4)},ci))
        ci['pair']['interval'][0]=0.
        self.assertFalse(passes(b[0],ci))


if __name__=='__main__':
    unittest.main()
