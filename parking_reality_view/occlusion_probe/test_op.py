"""No external files, image examples, detectors, or inference required."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from op_core import (ARMS, boxes, candidates, compose, decision, intervention, match,
                     np, owner, project, regions)
from op_public import evidence, stat


def rect(x,y,w,h,p=.8):
    return [x,y,x+w,y+h,p,3]


PARENT = rect(100,100,100,80)
CHILD = rect(110,122,44,40)
FREE = rect(350,320,50,50)
B = boxes([PARENT])


def offer(q=CHILD):
    return dict(q=np.asarray(q,float), owner=0, tag="H")


def record(o):
    return dict(u=B,base=B,offers=[o])


class Geometry(unittest.TestCase):
    def test_priority(self):
        chosen = candidates(B, [CHILD], [CHILD], [FREE], [FREE])
        self.assertEqual([(v["tag"],v["owner"]) for v in chosen], [("H",0),("J",None)])

    def test_no_duplicate(self):
        self.assertIsNone(owner(boxes([PARENT,CHILD]),np.array(CHILD)))
        self.assertFalse(candidates(B, [], [PARENT], [CHILD], []))

    def test_projection_is_an_involution(self):
        r = np.array([11,9,156,201])
        a = boxes([rect(41,52,23,11)])
        b = project(a, r, True)
        b[:, :4] -= np.tile(r[:2],2)
        x = project(b,r,True)
        x[:, :4] -= np.tile(r[:2],2)
        self.assertTrue(np.array_equal(x,a))
        self.assertEqual(project([],r,False).shape,(0,6))

    def test_equal_pixel_budget(self):
        frame = np.indices((400,500)).sum(axis=0).astype(np.uint8)
        frame = np.repeat((frame%2*254)[...,None],3,axis=-1)
        (u,m,x,c), _, ok = intervention(frame, B, offer())
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(u[:,::-1],m))
        self.assertEqual(np.sum(x!=u), np.sum(c!=u))
        self.assertFalse(((x!=u)&(c!=u)).any())
        self.assertGreater(np.sum(x!=u),0)

    def test_edge_has_no_counterfactual(self):
        q = dict(q=np.array(rect(1,1,88,87)),owner=None)
        _, _, sham = regions((90,90),boxes([]),q)
        self.assertIsNone(sham)

    def test_arbitration(self):
        small = boxes([CHILD])
        both = boxes([PARENT,CHILD])
        a = offer()
        self.assertTrue(decision(B,a,[both,both,B,both],True)["P"])
        self.assertFalse(decision(B,a,[both,both,B,both],False)["P"])
        self.assertFalse(decision(B,a,[both,both,both,both],True)["P"])
        self.assertFalse(decision(B,a,[both,both,[],both],True)["P"])
        self.assertFalse(decision(B,a,[both,small,B,both],True)["M"])
        self.assertFalse(decision(B,a,[small,small,[],small],True)["Z"])

    def test_one_to_one(self):
        q = boxes([rect(110,100,74,66)])
        # One RF observation hits both predictions; it cannot count twice.
        both = boxes([PARENT,rect(110,100,70,65)])
        self.assertEqual(len(match(both,q)[0]),1)
        self.assertFalse(decision(B,offer(both[1]),[q,q,B,q],True)["Z"])

    def test_external_no_parent(self):
        a = dict(tag="A",q=np.array(FREE),owner=None)
        e = boxes([])
        shown = boxes([FREE])
        a["vote"] = decision(B,a,[shown,shown,e,shown],True)
        arms = compose(record(a))
        self.assertEqual(tuple(arms),ARMS)
        self.assertEqual((len(arms["Out"]),len(arms["In"]),len(arms["Replace"])), (2,1,1))
        self.assertTrue(a["vote"]["P"])

    def test_replace_versus_add(self):
        a = offer()
        a["vote"] = dict(Z=True,M=True,P=True)
        z = record(a)
        atoms = compose(z)
        np.testing.assert_array_equal(atoms["Replace"],boxes([CHILD]))
        one, two = boxes([CHILD])[:,:4], boxes([CHILD,PARENT])[:,:4]
        self.assertEqual(stat(atoms["Replace"],one)["joint"],1)
        self.assertEqual(stat(atoms["P"],one)["joint"],0)
        self.assertEqual(evidence(z,one,None,True)["pair"],0)
        self.assertEqual(evidence(z,two,None,True)["pair"],1)
        self.assertEqual(evidence(z,two,np.array([100,100,141,159]),True)["owner_outside"],1)

    def test_blank_and_recorded_negative(self):
        empty = np.empty((0,4))
        self.assertEqual(stat(boxes([]),empty)["joint"],1)
        self.assertEqual(stat(B,empty)["joint"],0)
        self.assertEqual(stat(boxes([]),B)["ae"],1)

    def test_same_truth_not_new(self):
        a = offer(rect(110,110,72,64))
        a["vote"] = dict(Z=True,M=True,P=True)
        y = boxes([rect(109,106,82,68)])[:, :4]
        t = evidence(record(a),y,None,True)
        self.assertEqual((t["new"],t["same_target"],t["pair"]), (0,1,0))

    def test_rejected_pair(self):
        a = offer()
        a["vote"] = dict(Z=False,M=False,P=False)
        z, y = record(a), boxes([CHILD,PARENT])[:,:4]
        self.assertEqual(evidence(z,y,None,False)["held_pair"],1)
        self.assertEqual(evidence(z,y,None,True)["held_pair"],0)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            boxes([rect(1,3,-2,4)])
        with self.assertRaises(ValueError):
            boxes([rect(1,3,2,4,np.nan)])

    def test_legacy_end_of_line(self):
        from op_replay import original
        for kind in ("settings_local","capture","scale_predict","pklot","direct"):
            x=b"first\nsecond\n"
            expected=b"first\r\nsecond\r\n" if kind=="direct" else b"first\nsecond\r\n"
            self.assertEqual(original(x,kind),expected)
            self.assertEqual(original(x.replace(b"\n",b"\r\n"),kind),expected)
            self.assertNotEqual(original(x.replace(b"first",b"edited"),kind),expected)
        with self.assertRaises(ValueError):
            original(x,"op_predict")
        with self.assertRaises(ValueError):
            original(b"broken\rrecord\n","pklot")


if __name__ == "__main__":
    unittest.main()
