"""Synthetic tests. No CCTV, downloaded model, server, or ground-truth files needed."""
import itertools
import unittest
from collections import Counter

import numpy as np
from pycocotools import mask as coco

from data import ARMS, canvas, pack
from aggregate import gate, resample, table
from geometry import (Patch, allowed, bb, blob, compare, exclusive_leak, field, intersections,
                      match, overlaps, polygon, rectangle, score)
from audit import encode, rect_rle, image, audit_field, maxcard, official_iou
from inference import deepest, prompts, vote


def fake(boxes, native, rival=None, zoom=None):
    items = [pack(a) for a in native]
    masks = {k:list(items) for k in ARMS if k != 'R'}
    if zoom is not None:
        masks['Z'] = masks['C'] = [pack(a) for a in zoom]
        masks['G'] = [vote(a) for a in zip(items, items, masks['C'], strict=True)]
    return dict(masks=masks, boxes={key:boxes for key in 'VHY'}, neg=rival or [],
                zoom=list(range(len(boxes))) if zoom is not None else [], ncrops=0)


class Geometry(unittest.TestCase):
    def test_crop_roundtrip(self):
        rng = np.random.default_rng(742)
        for shape, fill in itertools.product(((1, 1), (1, 30), (7, 31), (111, 87)), (0, 1, .3, .9)):
            a = (rng.random(shape)<fill).astype('uint8')
            encoded = pack(a)
            np.testing.assert_array_equal(canvas(encoded, a.shape), a)
            np.testing.assert_array_equal(coco.decode(encode(encoded, *shape)), a)

    def test_offset(self):
        a = np.array([[0, 0, 1], [0, 1, 1]], np.uint8)
        out = pack(a, (11, 3))
        self.assertEqual(out[:4], [12, 3, 2, 2])
        np.testing.assert_array_equal(canvas(out, (24, 42)), coco.decode(encode(out, 24, 42)))
        with self.assertRaises(ValueError):
            blob(out, (8, 13))

    def test_ambiguous_assignment(self):
        a = np.array([[.99, .51], [.5, .49]])
        self.assertEqual(match(a,.5), {0:1, 1:0})
        self.assertEqual(match(a,.75), {0:0})
        self.assertEqual(match(np.empty((0,2)), .5), {})
        self.assertEqual(maxcard(a, .50), 2)

    def test_exhaustive_cardinality(self):
        for flat in itertools.product([.49, .50, .75, 1.], repeat=6):
            mat = np.array(flat).reshape(2, 3)
            for t in [.5, .75]:
                oracle = max(sum(mat[i, j] >= t for i, j in enumerate(perm))
                             for perm in itertools.permutations(range(3), 2))
                self.assertEqual(oracle, len(match(mat,t)))

    def test_raster_edges(self):
        for xyxy in ([1., 4., 9., 12.], [1.5, 4.5, 7.5, 10.5], [2.1, 3., 2.5, 9.],
                     [0., 0., 3., 23.], [7., 8., 7., 8.]):
            a = rectangle(xyxy, (23, 15))
            oracle = coco.decode(rect_rle(xyxy, 23, 15))
            self.assertEqual(a.area, oracle.sum())
            self.assertTrue(np.array_equal(a.p, oracle[a.y:a.b, a.x:a.r]))

    def test_surface_equality(self):
        rng = np.random.default_rng(12)
        masks = [np.uint8(rng.random((11,17))<c) for c in [0,.1,.3,.4,.5,.7,.85,.9,1]]
        data = [blob(pack(m), m.shape) for m in masks]
        rle = [coco.encode(np.asfortranarray(m)) for m in masks]
        np.testing.assert_allclose(overlaps(data, data[::-1]), official_iou(rle, rle[::-1]))
        self.assertEqual(intersections([], data).shape, (0, 9))

    def test_polygons(self):
        m = polygon([[1,1,4,1,4,4,1,4], [3,3,6,3,6,6,3,6]], (8,8))
        self.assertEqual(m.area, 17)
        self.assertEqual((m.x,m.y,m.w,m.h), (1,1,5,5))

    def test_exclusive_pixels(self):
        item = lambda x:Patch(x,0,np.ones((3,4),np.uint8))
        self.assertEqual(exclusive_leak(item(1), item(0), item(2)), 3)
        self.assertEqual(exclusive_leak(item(0), item(0), item(2)), 0)
        self.assertEqual(exclusive_leak(item(0), item(1), item(6)), 0)

    def test_centres_and_edges(self):
        b = np.array([[0., 0., 10., 10.], [5., 5., 8., 8.], [5., 5., 15., 15.]])
        np.testing.assert_array_equal(allowed(b, [5, 5, 5, 5], False), [1, 1, 1])
        np.testing.assert_array_equal(allowed(b, [5, 5, 5, 5], True), [0, 1, 0])
        np.testing.assert_array_equal(allowed(b, None, False), [1, 1, 1])
        self.assertEqual(bb(b,b,True)[0,1], 1.)

    def test_reassignment(self):
        self.assertEqual(dict(compare({3:.8,4:.74}, {3:.74,4:.75})),
                         dict(n=2,gained=1,lost=1,before_1e6=1540000,after_1e6=1490000))


class Intervention(unittest.TestCase):
    def test_own_and_rival(self):
        m = np.zeros((2,100,100),np.uint8)
        m[0,14:40,10:40] = 1
        m[1,14:40,35:60] = 1
        boxes = np.array([[10,14,40,40], [35,14,60,40]], float)
        ps, groups = prompts(boxes,m)
        self.assertEqual(len(ps[0]),4)
        for i,p in enumerate(ps):
            x,y = p[2]
            a,b = p[3]
            self.assertEqual((m[i,y,x], m[1-i,y,x]), (1,0))
            self.assertEqual((m[i,b,a], m[1-i,b,a]), (0,1))
        rev, _ = prompts(boxes[::-1],m[::-1])
        self.assertEqual(ps,rev[::-1])

    def test_fallbacks(self):
        m = np.zeros((1,80,100),np.uint8)
        ps, groups = prompts(np.array([[25.,25.,75.,55.]]), m)
        self.assertEqual(ps[0][2], (50.,40.))
        self.assertFalse(groups)
        self.assertEqual(deepest(np.ones((1,4),np.uint8),None), (0,0))

    def test_zoom_edge(self):
        m = np.ones((1,17,33),np.uint8)
        _, groups = prompts(np.array([[16,7,33,17]],float),m)
        self.assertEqual(list(groups),[(12,6,33,17)])
        p,g = prompts(np.empty((0,4)),np.zeros((0,17,33),np.uint8))
        self.assertEqual(p,[])
        self.assertFalse(g)

    def test_vote(self):
        rng = np.random.default_rng(63)
        for i in range(12):
            items = rng.binomial(1,i/12,size=(3,56,39)).astype(np.uint8)
            v = vote([pack(t) for t in items])
            np.testing.assert_array_equal(canvas(v, (56,39)), items.sum(axis=0)>=2)

    def test_independent_end_to_end(self):
        m = np.zeros((2,30,40),np.uint8)
        m[0,5:20,5:15] = m[1,5:20,15:25] = 1
        out = fake([[5,5,17,20],[13,5,25,20]],m,zoom=[m[0],m[0]])
        ref = dict(zone=[0,0,20,25], items=[
            dict(bbox=[5,5,12,15],segmentation=[[5,5,15,5,15,20,5,20]]),
            dict(bbox=[13,5,12,15],segmentation=[[15,5,25,5,25,20,15,20]])])
        centre, other = list(score(out,ref,(30,40)))
        self.assertEqual(centre[1]['Y']['pair75'],1)
        self.assertEqual(centre[1]['C']['pair75'],0)
        self.assertEqual(centre[1]['C']['leak5'],1)
        self.assertEqual(centre[1]['C']['directed'],2)
        self.assertEqual(other[1]['C']['gt'],1)
        tally = Counter()
        image(out,ref,40,30,dict(stats=centre[1],full=other[1]),tally)
        self.assertEqual(tally['tables'],20)
        audit_field(out,40,30,dict(site=field(out,(30,40))),tally)
        self.assertEqual(tally['panels'],1)

    def test_no_objects(self):
        out = fake([],[])
        ref = dict(zone=None,items=[])
        stat = next(score(out,ref,(10,15)))[1]
        image(out,ref,15,10,dict(stats=stat),Counter())
        audit_field(out,15,10,dict(site=field(out,(10,15))),Counter())

    def test_randomized_two_scorers(self):
        rng=np.random.default_rng(33157)
        checks=Counter()
        for j in range(512):
            W,H=72,56
            boxes=[]; raw=[]; alt=[]; items=[]
            for _ in range(j%9):
                x,y=map(int,rng.integers(0,[W-26,H-22]))
                r,t=(rng.integers(7,[26,22])+[x,y]).tolist()
                if rng.random()<.9:
                    items.append(dict(bbox=[x,y,r-x,t-y],segmentation=[[x,y,r,y,r,t,x,t]]))
                if rng.random()<.9:
                    b=np.clip(np.float64([x,y,r,t])+rng.normal(0,.8,size=4),0,[W,H,W,H])
                    boxes.append(b.tolist())
                    m=np.zeros((H,W),np.uint8)
                    m[y:t,x:r]=1
                    raw.append(np.roll(m,+1,axis=1))
                    alt.append(np.roll(m,-1,axis=0))
            data=fake(boxes,raw,zoom=alt)
            ref=dict(zone=[0,0,W-11,H-6],items=items)
            x,y=list(score(data,ref,(H,W)))
            image(data,ref,W,H,dict(stats=x[1],full=y[1]),checks)
            audit_field(data,W,H,dict(site=field(data,(H,W))),checks)
        self.assertEqual(checks['values'],133120)
        self.assertEqual(checks['panel_values'],5632)

    def test_cluster_bootstrap(self):
        d = {str(i):table() for i in range(4)}
        for i, v in enumerate(d.values()):
            for k in 'YC':
                v[k].update(gt=100,pred=100,tp50=96,tp75=60+i+3*(k=='C'),pairs=10,pair75=5+(k=='C'))
        ci = resample(d)
        np.testing.assert_allclose(ci['f75']['interval'], [.03,.03])
        self.assertEqual(resample(dict(reversed(list(d.items())))),ci)
        groups = {q:d['0'] for q in ['cnr','ndis']}
        checks = {q:ci for q in groups}
        self.assertTrue(gate(groups,checks)['contour'])
        d['0']['C']['tp50'] -= 2
        self.assertFalse(gate(groups,checks)['contour'])


if __name__ == '__main__':
    unittest.main()
