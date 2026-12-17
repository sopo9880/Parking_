"""Verify the actual point, loss, clipping, grouping and paired summary code locally."""
import unittest
import numpy as np
import torch

from pyramid import SIDE, GRID, targets, criterion, decode, points, Pyramid
from review_ds import validate
from continuity import lengths
from cross_ds import variant
from cross_math import CASES, summarize


class Targets(unittest.TestCase):
    def test_size_assignment(self):
        y=targets(np.array([[10,10,42,42],[50,50,98,98],[180,180,276,276]],float),
                  np.array([0,0,SIDE,SIDE]))
        self.assertEqual(set(GRID[y[:,0]==2,2]),{4.,8.,16.})
        self.assertTrue(np.all(y[y[:,0]==2,1:]>0))

    def test_window_does_not_supply_boxes(self):
        y=targets(np.empty((0,4)),np.array([0,0,SIDE,SIDE]))
        self.assertEqual(y[:,0].max(),1.)

    def test_masked_loss(self):
        y=torch.zeros((1,30,5))
        pred=torch.zeros((1,30,5),requires_grad=True)
        z,_=criterion(pred,y)
        z.backward()
        self.assertEqual(float(z.detach()),0.)
        self.assertEqual(float(pred.grad.abs().sum()),0.)

    def test_positive_loss(self):
        y=torch.tensor([[[2,4,4,4,4]]],dtype=torch.float32)
        z,other=criterion(torch.zeros_like(y),y)
        self.assertAlmostEqual(float(other[1]),0.)
        self.assertGreater(z,0.)

    def test_no_predictions(self):
        empty=torch.full((len(points(32,64)),5),-10.)
        self.assertEqual(decode(empty,24,60).shape,(0,5))

    def test_padding_and_duplicates(self):
        raw=torch.zeros((len(points(32,32)),5))
        raw[:,0]=-20.
        raw[[0,1,7],0]=10.
        out=decode(raw,12,12)
        self.assertEqual(len(out),1)
        self.assertEqual(out[0,:4].tolist(),[0.,0.,12.,12.])

    def test_shape(self):
        torch.set_num_threads(2)
        with torch.no_grad():
            y=Pyramid().eval()(torch.zeros((1,64,96,3),dtype=torch.uint8))
        self.assertEqual(tuple(y.shape),(1,len(points(64,96)),5))


class Boundaries(unittest.TestCase):
    def test_clock(self):
        x=np.zeros((12,12,3),np.uint8)
        for gap in [0,1861,True,float("nan"),"300"]:
            with self.assertRaises(ValueError):
                validate(x,x,gap)
        validate(x,x,1860)

    def test_shape(self):
        x=np.zeros((12,12,3),np.uint8)
        for other in (x[:,:8],x[:,:,0],x.astype(float),None):
            with self.assertRaises(ValueError):
                validate(x,other,60)

    def test_shape_groups(self):
        self.assertEqual(variant("seen","S"),"D")
        self.assertEqual(variant("held","V"),"D")
        self.assertEqual(variant("held75","S"),"O75")
        self.assertEqual(variant("seen75","V"),"O75")

    def test_streak(self):
        z=lengths({1:2,2:3,3:4,4:5,9:10})
        self.assertEqual((z["longest"],z["single"],z["runs"],z["links"]),(4,1,2,5))

    def test_streak_cycle(self):
        with self.assertRaises(ValueError):
            lengths({1:2,2:1})

    def test_branch(self):
        with self.assertRaises(ValueError):
            lengths({1:3,2:3})

    def test_paired_days(self):
        c=dict(hit=1,pred=3,neither=4)
        total={k:2*v for k,v in c.items()}
        data={k:dict(total=total,cameras={"a":c,"b":c},days=[c,c]) for k in CASES}
        r=summarize(data)
        self.assertTrue(all(s["diff"]==s["ci"]["high"]==s["ci"]["low"]==0 for s in r.values()))


if __name__=="__main__":
    unittest.main()
