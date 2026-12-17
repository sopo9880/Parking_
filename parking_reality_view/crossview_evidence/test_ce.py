"""Self-contained CE01 tests. Nothing here needs the field or public image archives."""
from copy import deepcopy
import json
import unittest
import numpy as np

from check_bundle import arithmetic, REPORT
import ce_public as pub
import ce_field as field
from ce_diag import remove
from ce_audit import group, audit_counts
from ce_score import distinct_pairs, gates
from change import centered, intensity, margins, propose, support, members


class Signals(unittest.TestCase):
    def test_reject_invalid(self):
        for v in (np.ones((2,2))*np.nan, -np.ones((2,2)), np.array([])):
            with self.assertRaises(ValueError):
                centered(v)
        with self.assertRaises(ValueError):
            intensity(np.ones((3,5,3)))

    def test_constant_and_shared_pulse(self):
        x=np.repeat(np.arange(100)[:,None],6,axis=1)
        value,bits=centered(x)
        self.assertFalse(np.any(value))
        self.assertFalse(bits.any())
        self.assertTrue(np.isfinite(intensity(np.ones((20,24),np.uint8))).all())

    def test_winner_must_beat_row_and_column(self):
        m=np.array([[.70,.70,.30],[.30,.20,.78],[.20,.10,.74]])
        self.assertFalse(margins(m).any())
        m[2,2]=.65
        self.assertEqual(np.argwhere(margins(m)).tolist(),[[1,2]])

    def test_duplicate_support_does_not_inflate_votes(self):
        self.assertEqual(support(np.ones(9,bool),np.ones(9,bool),[0]*6+[2]*3),2)

    def test_minimum_support_and_mismatch(self):
        a=np.eye(24)
        self.assertEqual(propose([(a,a,np.arange(24))]*2)[0],[])
        with self.assertRaises(ValueError):
            propose([(a,a[:2],np.arange(24))]*2)
        with self.assertRaises(ValueError):
            propose([(a,a,np.arange(24))])

    def test_partial_recurrence_is_insufficient(self):
        rng=np.random.default_rng(713)
        left=rng.uniform(size=(140,10))
        right=left[:,::-1]
        full=(left,right,np.arange(140)//20)
        short=(left,right,np.zeros(140,int))
        self.assertEqual(members(propose([full,full])[0]),{(a,9-a) for a in range(10)})
        self.assertFalse(propose([full,short])[0])

    def test_orthogonal_projector(self):
        a=np.tile(np.arange(70,dtype=float)[:,None],(1,12))
        a/=np.linalg.norm(a,axis=0)
        residual,share=remove(a)
        self.assertAlmostEqual(share,1)
        self.assertLess(np.linalg.norm(residual),1.e-5)


class Site(unittest.TestCase):
    def test_lag_sign_and_limits(self):
        raw=np.arange(60)[:,None,None]*np.ones((1,3,4))
        for lag in range(-4,5):
            a,b,t=field.align(raw,2,(0,1),lag)
            np.testing.assert_array_equal(b-a,np.full_like(a,lag))
            self.assertEqual(len(t),60-abs(lag))
        with self.assertRaises(ValueError):
            field.align(raw,2,(0,1),5)

    def test_interval_never_uses_boundary_frame(self):
        ticks=np.array([v for v in range(90) if v%5==0 or v%2==0])
        rng=np.random.default_rng(717)
        images=rng.integers(0,255,size=(len(ticks),3,122,216),dtype=np.uint8)
        a=field.timeline(images,ticks,(3,7))
        images[(ticks<30)|(ticks>=70)]=0
        b=field.timeline(images,ticks,(3,7))
        for f in field.RATES:
            self.assertEqual(a[f].shape,(3*f,3,48))
            np.testing.assert_array_equal(a[f],b[f])

    def test_delay_and_null(self):
        for tests in field.controls().values():
            self.assertEqual(tests["None"]["passed"],0)
            for d in ("1","-1"):
                self.assertEqual(tests[d]["selected"],int(d))
                self.assertEqual(tests[d]["recovery"],6)

    def test_rate_and_spatial_agreement(self):
        a={2:{"lag":0},5:{"lag":3}}
        b=[dict(i=i,j=i+7,ok=True) for i in range(3)]
        scores={2:b,5:b}
        self.assertFalse(field.stable(a,scores)["candidate"])
        a[5]["lag"]=2
        self.assertTrue(field.stable(a,scores)["candidate"])
        scores[5]=b[:-1]
        self.assertFalse(field.stable(a,scores)["candidate"])


class Public(unittest.TestCase):
    def test_calendar_spacing(self):
        data=[0,30,60,90,120,150,220,460]
        result=list(pub.transitions(data,data))
        self.assertIn((0,120,0,120),result)
        self.assertNotIn((0,150,0,150),result)
        self.assertNotIn((220,460,220,460),result)
        self.assertEqual(list(pub.transitions([0,30],[6,36])),[])

    def test_unavailable_first_half(self):
        empty={i:{} for i in range(15)}
        matches,used=pub.nominate(empty,empty,list(range(15)))
        self.assertEqual(used,{"n":[0]})
        self.assertTrue(all(not links for links in matches.values()))

    def test_never_merge_by_transitivity(self):
        a,b,c,d=(1,1),(2,1),(3,1),(2,2)
        self.assertEqual(pub.preserve({(a,b)},{(b,c)}),{(a,b)})
        self.assertEqual(pub.preserve({(a,b)},{(a,c),(b,c)}),{(a,b),(a,c),(b,c)})
        self.assertEqual(pub.preserve({(a,b)},{(a,d)}),{(a,b)})
        with self.assertRaises(ValueError):
            group([a,b,c],{(a,b),(b,c)})
        with self.assertRaises(ValueError):
            group([b,d],{(b,d)})

    def test_ambiguous_exact_count(self):
        a,b,c=(1,1),(2,1),(3,1)
        ids={1:{1:7},2:{1:7},3:{}}
        v=audit_counts([[a,b,c]],[a,b,c],ids,{7})
        self.assertEqual((v["joint"],v["correct_collapse"],v["unverified_collapse"]),(1,1,1))
        self.assertFalse(v["joint"] and not v["unverified_collapse"])

    def test_wrong_location_can_hide_an_omission(self):
        a,b,c=(1,1),(2,1),(3,1)
        ids={1:{1:7},2:{1:8},3:{}}
        v=audit_counts([[a,b],[c]],[a,b,c],ids,{7,8})
        self.assertEqual((v["exact"],v["joint"],v["collapsed_different"]),(1,0,1))

    def test_both_detected_does_not_imply_same_place(self):
        edge=((1,1),(2,2))
        stamps={(edge,"d",0,0),(edge,"d",20,23)}
        flags={(1,"d",0):{1:1}, (2,"d",0):{2:1},(1,"d",20):{1:1}}
        records=distinct_pairs(stamps,{1:{1:51},2:{2:17}},flags)
        self.assertEqual(records["different"]["both"],1)
        self.assertEqual(records["different"]["missing"],1)

    def test_public_summaries_and_damage(self):
        data=json.loads((REPORT/"metrics.json").read_bytes())
        self.assertTrue(arithmetic(data))
        report=data["data"]["public"]
        self.assertEqual(report["gates"],gates(report["methods"]))
        altered=deepcopy(data)
        altered["data"]["site"]["field"]["12"]["rates"]["2"]["locked"]=2
        with self.assertRaises(ValueError):
            arithmetic(altered)
        altered=deepcopy(data)
        altered["data"]["audit"]["path"]="recording"
        with self.assertRaises(ValueError):
            arithmetic(altered)


if __name__=="__main__":
    unittest.main()
