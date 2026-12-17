"""Synthetic guardrails. No network, weights, previous predictions or field imagery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json
import unittest

import numpy as np
from pa_core import Panel, compare, gray, match, boxes
from pa_review import commit_one, order, validate


def patch():
    y,x = np.indices((80,100))
    return np.where((x//7+y//9)%2,180,45).astype(np.uint8)


def box(dx=0,score=.7):
    return [10+dx,10,48+dx,69,score,2]


class Texture(TestCase):
    def test_same_texture_brightness(self):
        self.assertTrue(compare(patch(),patch()+20,box()))
        self.assertFalse(compare(patch(),patch()+27,box()))

    def test_changed_and_flat(self):
        self.assertFalse(compare(patch(),255-patch(),box()))
        self.assertFalse(compare(patch()*0,patch()*0,box()))

    def test_small_and_invalid(self):
        self.assertFalse(compare(patch(),patch(),[10,10,14,15]))
        with self.assertRaises(ValueError):
            gray(patch().astype(float))
        with self.assertRaises(ValueError):
            compare(patch(),patch()[1:],box())

    def test_bgr(self):
        self.assertTrue(np.array_equal(gray(np.dstack([patch()]*3)),patch()))

    def test_no_double_credit(self):
        i,_=match(boxes([box(),box(1)]),boxes([box(0)]))
        self.assertEqual(len(i),1)


class Causality(TestCase):
    def ready(self):
        p=Panel()
        for t in (0,1):
            p.push(t,patch(),[box()])
        return p

    def test_anchor_requires_two_actual_hits(self):
        p=Panel()
        p.push(0,patch(),[box()])
        v,_=p.push(1,patch(),[])
        self.assertFalse(len(v["C"]))

    def test_bounded_age_no_feedback(self):
        p=self.ready()
        self.assertEqual([len(p.push(t,patch(),[])[0]["T"]) for t in (2,3,4,5)],[1,1,0,0])

    def test_cancel_across_intervening_gap(self):
        p=self.ready()
        first,_=p.push(2,255-patch(),[])
        self.assertEqual(len(first["C"]),1)
        self.assertEqual(len(first["G"]),0)
        self.assertEqual(len(p.push(3,patch(),[])[0]["T"]),0)

    def test_new_weak_unchanging_defer_only_once(self):
        p=Panel()
        for t in range(2):
            p.push(t,patch(),[])
        for t in (2,3):
            v,z=p.push(t,patch(),[box(score=.51)])
            self.assertEqual(len(v["T"]),t-2)
            self.assertEqual(z["deferred"],[0] if t==2 else [])

    def test_new_strong_or_changed_keep(self):
        for score,image in ((.55,patch()),(.3,255-patch())):
            p=Panel()
            p.push(0,patch(),[])
            p.push(1,patch(),[])
            self.assertEqual(len(p.push(2,image,[box(score=score)])[0]["T"]),1)

    def test_conflict_on_inner_witness(self):
        p=self.ready()
        v,_=p.push(2,patch(),[[14,12,28,34,.9,2]])
        self.assertEqual(len(v["T"]),1)
        self.assertEqual(len(v["C"]),1)

    def test_non_recording_query(self):
        p=self.ready()
        projected=p.push(1.5,255-patch(),[],record=False)[0]
        self.assertEqual(len(projected["T"]),0)
        self.assertEqual(len(p.push(2,patch(),[])[0]["T"]),1)

    def test_order_and_geometry(self):
        p=self.ready()
        for t in (0,1,float("nan")):
            with self.assertRaises(ValueError):
                p.push(t,patch(),[])
        with self.assertRaises(ValueError):
            p.push(2,patch()[1:],[])

    def test_independent_panels(self):
        a,b=self.ready(),Panel()
        self.assertEqual(len(b.push(2,patch(),[])[0]["T"]),0)
        self.assertEqual(len(a.push(2,patch(),[])[0]["T"]),1)

    def test_immutable_past(self):
        a=Panel()
        src=patch()
        out=a.push(0,src,[box()])[0]
        out["R"][:]=0
        src[:]=0
        a.push(1,patch(),[box()])
        self.assertEqual(len(a.push(2,patch(),[])[0]["T"]),1)


class Forms(TestCase):
    def blank(self):
        return dict(sample=1,panel=1,all_boxes_xyxy=[],visible_vehicle_count=0,
                    uncertain_regions=[],view_complete=True,notes=None)

    def test_queue(self):
        a,b = order("first"),order("second")
        self.assertEqual(len(a),72)
        self.assertEqual(set(a),set(b))
        self.assertNotEqual(a,b)
        with self.assertRaises(ValueError):
            order("../other")

    def test_no_forced_unknown(self):
        v=self.blank()
        v["uncertain_regions"]=[[0,0,12,34]]
        with self.assertRaises(ValueError):
            validate(v)
        v["view_complete"]=False
        validate(v)

    def test_bad_boxes(self):
        for k,v in (("sample",True), ("visible_vehicle_count",1), ("all_boxes_xyxy",[[0,0,865,486]]),
                    ("view_complete",None),("panel",4)):
            with self.assertRaises(ValueError):
                validate({**self.blank(),k:v})

    def test_write_once(self):
        with TemporaryDirectory() as temp:
            f=Path(temp)/"form.json"
            row=self.blank()
            commit_one(f,row)
            with self.assertRaises(FileExistsError):
                commit_one(f,dict(row,view_complete=False))
            self.assertEqual(json.loads(f.read_bytes()),row)


if __name__=="__main__":
    unittest.main()
