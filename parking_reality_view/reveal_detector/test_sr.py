"""Pure synthetic cases. No model downloads, source pictures or training required."""
import unittest
from collections import Counter
import itertools
import numpy as np
import torch

from common import sample
from inputs import pairs
from network import layout,local_pixels,target,training_loss,ChangeHead,proposals
from associate import (rects,overlap,match,difference,unmatched,current_only,snap,augment,decide,
                       window,truth)
from calibrate import choose
from predict import cover
from fit import valid


def fixture():
    a=[[0,0,8,8],[8,0,16,8]]
    b=[[0,0,8,8],[16,0,24,8]]
    pair=dict(I0=a,I=b,H=b,allS=[],allT=[])
    for k in ('in','out'):
        for m in ('T','N','S'):
            pair[k+m]=[]
        pair[k+'D']=[.25,.0]
    return pair,dict(B=.5,C=.15,T=.3,S=.3,allT=.4,allS=.4)


class Cases(unittest.TestCase):
    def setUp(self):
        self.a=rects([[0,0,8,8],[8,0,16,8]])
        self.b=rects([[0,0,8,8],[16,0,24,8]])
        self.empty=rects([])

    def test_sample_is_in_range(self):
        self.assertEqual(sample(list(range(8)),4),[1,3,5,7])
        with self.assertRaises(ValueError):
            sample([],2)

    def test_time_and_boundary(self):
        rows=[dict(cam=c,day=d,uid=k,sec=t) for k,(c,d,t) in enumerate(
            [('a','x',0),('a','x',1860),('a','x',3721),('a','x',3721),('b','x',3722),('b','y',3723)])]
        self.assertEqual(pairs(rows,[1]),[(0,1)])

    def test_duplicate(self):
        self.assertFalse(valid([[0,0,1,1,12]]*2))
        self.assertTrue(valid([[0,0,1,1,12]]))
        self.assertFalse(valid([[0,0,1,1,None]]))
        self.assertFalse(valid([[0,0,1,1,0]]))

    def test_region(self):
        b=rects([[0,0,8,8],[4,4,8,8],[9,9,19,19]])
        self.assertEqual(window(b,[4,4,4,4]).tolist(),[True,True,False])
        self.assertEqual(window(b,[4,4,4,4],True).tolist(),[False,True,False])

    def test_empty(self):
        self.assertEqual(match(overlap(self.empty,self.a),.5),{})
        self.assertEqual(match(overlap(self.b,self.empty),.5),{})
        self.assertEqual(current_only([],.3).shape,(0,4))
        self.assertEqual(truth(dict(cars=[]))[0].shape,(0,4))

    def test_truth(self):
        b,i,ok,a=truth(dict(cars=[[3,4,8,5,7,33.]]))
        self.assertTrue(ok)
        self.assertEqual((b.tolist(),i,a.tolist()),([[3,4,11,9]],[7],[33.]))

    def test_bad_boxes(self):
        for invalid in ([[0,0,0,1]],[[1,2,-3,4]],[[0,0,np.nan,1]]):
            with self.assertRaises(ValueError):
                rects(invalid)

    def test_cardinality(self):
        self.assertEqual(match(np.array([[1.,.5],[.5,.49]]),.5),{0:1,1:0})

    def test_small_permutations(self):
        r=np.random.default_rng(92)
        for _ in range(128):
            m=r.random((4,4))
            best=max((sum(a>=.5 for a in x),sum(a for a in x if a>=.5))
                     for x in ([m[i,j] for i,j in enumerate(p)] for p in itertools.permutations(range(4))))
            got=match(m,.5)
            self.assertEqual(len(got),best[0])
            self.assertAlmostEqual(sum(m[i,j] for i,j in got.items()),best[1])

    def test_nms(self):
        a=[[0,0,8,8,.4],[1,0,9,8,.8],[20,0,28,8,.2]]
        self.assertEqual(current_only(a,.4).tolist(),[[1,0,9,8]])

    def test_correct_extent(self):
        corrected=snap(rects([[1,0,9,8],[2,0,10,8]]),self.a[:1])
        self.assertEqual(corrected.tolist(),[[0,0,8,8],[2,0,10,8]])

    def test_augment(self):
        c=rects([[1,1,2,2],[16,0,20,4]])
        self.assertEqual(augment(self.a,c).tolist(),self.a.tolist()+[[16,0,20,4]])
        self.assertEqual(augment(self.empty,c).tolist(),c.tolist())

    def test_photometry(self):
        a=np.zeros((8,24,3),np.uint8)
        b=a.copy()
        b[:,:8,1]=255
        np.testing.assert_allclose(difference(a,b,self.a),[1/3,0])
        self.assertEqual(len(difference(a,b,self.empty)),0)
        with self.assertRaises(ValueError):
            difference(a,b[:6],self.a)

    def test_no_previous_box_injection(self):
        pair,cut=fixture()
        pair['allT']=[[24,0,30,6,.4]]
        r=decide(pair,cut)
        self.assertEqual(r['loc']['A'].tolist(),self.b.tolist()+[[24,0,30,6]])
        self.assertEqual(r['in']['B'].tolist(),[[16,0,24,8]])
        self.assertEqual(r['out']['B'].tolist(),[[8,0,16,8]])
        self.assertEqual(r['in']['C'].tolist(),self.b.tolist())

    def test_temporal_mismatch_control(self):
        pair,cut=fixture()
        pair['inN']=[[0,0,7,7,.29]]
        pair['inT']=[[0,0,7,7,.30]]
        r=decide(pair,cut)
        self.assertEqual(len(r['in']['N']),0)
        self.assertEqual(r['in']['T'].tolist(),[[0,0,8,8]])
        self.assertEqual(r['in']['R'].tolist(),[[0,0,7,7]])

    def test_calibration_tie(self):
        row={c:Counter(hits=n,pred=10,gt=10) for c,n in [('ufpr04',5),('pucpr',2)]}
        best,_=choose({.45:row,.5:row})
        self.assertEqual(best['cut'],.5)
        self.assertAlmostEqual(best['mean_f1'],.35)

    def test_color_layout(self):
        x=local_pixels(torch.zeros(1,3,24,16))
        self.assertEqual(tuple(x.shape),(1,28,3,2))
        self.assertTrue(torch.all(x==-1))
        self.assertEqual(layout((720,1280),(68,120)),(.75,0,2))
        self.assertEqual(layout((750,1000),(92,120)),(.96,0,8))

    def test_same_location_different_marked_car(self):
        src=dict(cars=[[0,0,8,8,4,49]],zone=[0,0,32,32])
        cur=dict(cars=[[0,0,8,8,7,50],[1,1,7,7,8,39]],zone=src['zone'])
        y,n=target(src,cur,(32,32),(4,4))
        self.assertEqual(n,(2,1))
        self.assertEqual(float(y[1].sum()),1)
        self.assertEqual(float(target(src,src,(32,32),(4,4))[0][1].sum()),0)

    def test_center_decode_and_clipping(self):
        def raw(a,b):
            z=torch.zeros((1,6,4,4))
            z[:,:2]=-20
            z[0,1,1,1]=20
            z[0,2:4]=.5
            return z
        x=torch.zeros((220,4,4))
        loc,evt=proposals(raw,x,x,(32,32))
        self.assertEqual(len(loc),0)
        self.assertEqual(evt[0,:4].tolist(),[8,8,16,16])

    def test_empty_train_loss(self):
        out=torch.zeros(1,6,2,2,requires_grad=True)
        y=torch.zeros(1,7,2,2)
        y[:,6]=1
        loss,stats=training_loss(out,y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats[-1]),0)

    def test_structure(self):
        self.assertEqual(sum(p.numel() for p in ChangeHead().parameters()),153798)

    def test_stripe(self):
        im=np.zeros((80,100,3),np.uint8)
        x,band=cover(im,2)
        self.assertEqual(band,[40,75])
        self.assertTrue(np.all(x[:,40:75]==114) and not im.any())


if __name__=='__main__':
    unittest.main()
