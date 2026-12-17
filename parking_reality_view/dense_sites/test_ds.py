"""Synthetic tests: no photographs, no checkpoints and no camera assumptions."""
import unittest
import numpy as np
from layer import rects, overlap, match, additions, independent, residual, between, report
from evaluate_ds import endpoint, pair, score
from judge import quality, learn, metrics, blocks

A = [10,10,30,30]
B = [40,10,60,30]
C = [70,10,90,30]


def row(b,tag):
    l,t,r,d = b
    return [l,t,r-l,d-t,tag,(r-l)*(d-t)]


def stage(tracks=(),base=(),extra=(),window=(0,0,100,100)):
    record = dict(zone=window,cars=[row(*v) for v in tracks])
    packet = {"I":base,"H":extra}
    return endpoint(packet,record,"H",None)


class Geometry(unittest.TestCase):
    def test_nested(self):
        a,b = rects([A]),rects([[12,12,14,16]])
        self.assertLess(overlap(a,b)[0,0],.35)
        self.assertEqual(overlap(a,b,True)[0,0],1)
        self.assertEqual(len(additions(a,b)),0)

    def test_disjoint(self):
        a,b = rects([A]),rects([A,B,C])
        self.assertEqual(additions(a,b).tolist(),[B,C])

    def test_invalid_geometry(self):
        for x in [[0,1,1,1],[0,0,np.nan,5],[1,1,0,0]]:
            with self.assertRaises(ValueError):
                rects([x])

    def test_cut(self):
        self.assertEqual(independent([A+[.499],B+[.5]],.5).tolist(),[B])
        for c in [1.1,-1,np.nan]:
            with self.assertRaises(ValueError):
                independent([A+[c]],.5)

    def test_empty(self):
        self.assertEqual(overlap(rects([]),rects([B])).shape,(0,1))
        self.assertEqual(between(rects([]),rects([])),{})

    def test_max_cardinality(self):
        self.assertEqual(match(np.array([[.99,.50],[.50,.49]]),.5),{0:1,1:0})

    def test_max_weight(self):
        self.assertEqual(match(np.array([[.99,.50],[.50,.65]]),.5),{0:0,1:1})

    def test_exact_gates(self):
        self.assertFalse(match(np.array([[.299999]]),.3))
        self.assertEqual(match(np.array([[.3]]),.3),{0:0})
        self.assertEqual(match(np.array([[.5]]),.5),{0:0})

    def test_immutable_links(self):
        old = rects([A,B])
        now = rects([[18,10,38,30],C])
        matched = between(old,now)
        self.assertEqual(matched,{0:0})
        self.assertEqual(residual(old,now,rects([C]),rects([A,B]),matched),{0:0,1:2,3:1})

    def test_endpoint_cutoff(self):
        _,s = stage([(A,1),(B,2)],[A,B],[],(0,0,20,20))
        self.assertEqual((s["gt"],s["obs"],s["full_obs"]),(1,1,2))

    def test_ambiguous_prior(self):
        _,s = stage([(A,1)],[[17,10,37,30]],[A])
        self.assertEqual((s["single_ok"],s["correct"],s["added"]),(1,0,0))


class DoubleMiss(unittest.TestCase):
    def test_repaired(self):
        side,_ = stage([(A,1)],[],[A])
        c = pair(side,side)
        self.assertEqual((c["neither"],c["pred"],c["hit"],c["tiny_hit"]),(1,1,1,1))

    def test_side_only(self):
        old,_ = stage([(A,1)],[],[A])
        now,_ = stage([(A,1)])
        c = pair(old,now)
        self.assertEqual((c["neither"],c["pred"],c["only"],c["hit"]),(1,0,1,0))

    def test_missing(self):
        empty,_ = stage([(A,1)])
        self.assertEqual(pair(empty,empty)["none"],1)

    def test_detached(self):
        old,_ = stage([(A,1)],[],[A])
        now,_ = stage([(B,1)],[],[B])
        self.assertEqual(pair(old,now)["detached"],1)

    def test_swapped(self):
        old,_ = stage([(A,1),(B,2)],[],[A,B])
        now,_ = stage([(A,2),(B,1)],[],[A,B])
        s = pair(old,now)
        self.assertEqual((s["hit"],s["different"],s["detached"]),(0,2,2))

    def test_replacement_not_identity(self):
        a,_ = stage([(A,1)],[],[A])
        b,_ = stage([(A,2)],[],[A])
        c = pair(a,b)
        self.assertEqual([c[k] for k in ("neither","hit","pred","different","in_gt","out_gt")],
                         [0,0,1,1,1,1])

    def test_mapped_one_side(self):
        a,_ = stage([(A,1)],[],[A])
        b,_ = stage([],[],[A])
        self.assertEqual(pair(a,b)["one_unassigned"],1)
        self.assertEqual(pair(b,b)["both_unassigned"],1)

    def test_duplicate_id_rejected(self):
        a,s = stage([(A,1),(B,1)],[],[A,B])
        self.assertEqual(s["added_ok"],2)
        self.assertEqual(pair(a,a),{"skip":1})

    def test_null_id_rejected(self):
        a,_ = stage([(A,None)])
        self.assertEqual(pair(a,a),{"skip":1})

    def test_camera_window_blocks(self):
        a,_ = stage([(A,1)],[],[A],(50,0,50,100))
        b,_ = stage([(A,1)],[],[A])
        c = pair(a,b)
        self.assertEqual([c[k] for k in ("same","neither","pred","in_gt","out_gt")],[0]*5)

    def test_duplicates_at_score(self):
        _,s = stage([(A,1)],[],[A,A])
        self.assertEqual((s["added_ok"],s["competition"]),(1,1))

    def test_error_types(self):
        _,s = stage([(A,1)],[],[B,[19,10,39,30]])
        self.assertEqual((s["far"],s["off"]),(1,1))

    def test_prior_no_miss(self):
        a,_ = stage([(A,1)],[A],[A])
        b,_ = stage([(A,1)],[],[A])
        self.assertEqual(pair(a,b)["neither"],0)

    def test_repeated_image(self):
        labels={i:dict(zone=[0,0,100,100],cars=[row(A,1)]) for i in range(3)}
        frames={i:dict(pixel=i,cam="odd",day=0) for i in labels}
        packets={i:{"I":[],"H":[A]} for i in labels}
        scores=score(dict(frames=frames,pairs=[[0,1],[1,2]]),labels,packets,"H",None)
        self.assertEqual((scores["total"]["gt"],scores["total"]["neither"]),(3,2))


class Alarm(unittest.TestCase):
    def test_lose_change(self):
        old,_=stage([],[],[A])
        now,_=stage([(A,1)],[A],[])
        self.assertEqual(pair(old,now)["in_lost"],1)
        self.assertEqual(pair(now,old)["out_lost"],1)

    def test_tradeoff(self):
        old,_=stage([],[],[A])
        now,_=stage([(A,1),(B,2)],[A],[B])
        c=pair(old,now)
        self.assertEqual([c["in_"+k] for k in ["gt","b_tp","d_tp","lost","gained"]],[2,1,1,1,1])

    def test_cut_event_when_hidden(self):
        old,_=stage([(A,1)],[],[],(40,40,20,20))
        now,_=stage([(A,1)],[A],[])
        self.assertEqual(pair(old,now)["in_gt"],0)

    def test_public_report(self):
        result=report([A],[A],[B+[.7],C+[.8]],[C+[.9]],.5)
        self.assertEqual(result["old"]["observed"],[A])
        self.assertEqual(result["old"]["review"][0]["state"],"unknown")
        self.assertEqual(result["old"]["review"][1]["state"],"estimated_link")
        self.assertEqual(result["now"]["review"][0]["other"],1)

    def test_empty_report(self):
        self.assertEqual(report([],[],[],[],.4)["old"],dict(observed=[],review=[]))


class Decision(unittest.TestCase):
    def test_f05_tie(self):
        grid=[dict(cut=t,hit=1,pred=2,neither=30) for t in [.25,.3]]
        self.assertEqual(learn(grid)["cut"],.3)

    def test_f05_fallback(self):
        grid=[dict(cut=.5,added_ok=7,added=11,neither=29,gt=10,correct=2)]
        self.assertEqual(learn(grid)["target"],"positions")

    def test_no_opportunity(self):
        self.assertEqual(quality(0,0,0)["f1"],None)
        self.assertEqual(quality(0,2,0)["f1"],0)

    def test_same_days(self):
        rows = [dict(hit=3,pred=5,neither=4)]*2
        data = blocks({k:dict(days=rows) for k in ("D","H","R")})
        self.assertEqual(data["D-R"]["high"],0)
        self.assertEqual(data["D-H"]["n"],20000)

    def test_empty_days(self):
        rows=[dict(hit=0,pred=0,neither=0)]*2
        data=blocks({k:dict(days=rows) for k in ("D","H","R")})
        self.assertEqual(data["D-R"],dict(low=None,high=None,n=0))

    def test_not_hiding_net_losses(self):
        a,_ = stage([],[],[A])
        b,z = stage([(A,1),(B,2)],[A],[B])
        z.update(pair(a,b))
        verdict=metrics(z)["in"]
        self.assertEqual((verdict["loss"],verdict["safe"]),(.5,False))


if __name__=="__main__":
    unittest.main()
