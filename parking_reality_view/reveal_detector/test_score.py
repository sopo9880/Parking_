"""Constructed examples for all score partitions and the alternate audit."""
from copy import deepcopy
from collections import Counter
import unittest
import numpy as np
from associate import decide,json_arrays,match,overlap,rects
from score import score,nearby,locations,stress
from audit import graph,size,verify_saved
from measures import f1,ratio,tiny,precision,intervals,GROUPS
from test_sr import fixture


def benchmark():
    past=dict(cars=[[0,0,8,8,1,45],[8,0,8,8,2,40]],zone=[0,0,32,32])
    now=dict(cars=[[0,0,8,8,3,45],[16,0,8,8,4,41]],zone=[0,0,32,32])
    inp,cut=fixture()
    inp['inT']=[[0,0,8,8,.6],[16,0,24,8,.7]]
    out=json_arrays(decide(inp,cut))
    return dict(raw=inp,decisions=out),past,now,cut


class Metrics(unittest.TestCase):
    def test_replacement(self):
        item,p,n,c=benchmark()
        r=score(item,p,n)
        self.assertEqual(r['in']['T']['replacement_hit'],1)
        self.assertEqual(r['in']['B']['replacement_hit'],0)
        self.assertEqual(r['in']['B']['open_hit'],1)
        self.assertEqual(r['in']['C']['hit'],2)
        self.assertEqual(r['out']['B']['gt'],2)
        self.assertEqual(r['loc']['I']['hit'],2)
        self.assertEqual(r['in']['T']['outside_I'],0)

    def test_counters(self):
        item,p,n,c=benchmark()
        original=score(item,p,n)
        checks=Counter()
        verify_saved(0,item,original,p,n,c,checks)
        self.assertEqual(checks['fields'],72)
        original['in']['T']['hit']+=1
        with self.assertRaises(ValueError):
            verify_saved(0,item,original,p,n,c,Counter())

    def test_invalid_ID_skips_changes_only(self):
        item,p,n,c=benchmark()
        p['cars'][0][4]=0
        r=score(item,p,n)
        self.assertEqual(r['counts']['id_skipped'],1)
        self.assertEqual(r['loc']['I']['hit'],2)
        self.assertEqual(r['in']['B'],{})

    def test_growth_and_persistence(self):
        item,p,n,c=benchmark()
        p['cars']=[[0,0,20,20,3,150],[16,0,8,8,5,37]]
        n['cars'][0][5]=300
        r=score(item,p,n)
        self.assertEqual(r['loc']['I']['reveal_hit'],1)
        self.assertEqual(r['in']['T']['false_persistent'],1)
        p['cars'][0][5]=175
        self.assertEqual(score(item,p,n)['loc']['I']['reveal_hit'],0)

    def test_artificial_intervention(self):
        item,p,n,c=benchmark()
        item['stress']=dict(item,band=[0,10])
        r=score(item,p,n)
        t=r['stripe']['T']
        self.assertEqual((t['hidden_gt'],t['untouched_hit']),(1,1))
        verify_saved(0,item,r,p,n,c,Counter())
        item['stress']['band']=[2,5]
        self.assertEqual(score(item,p,n)['stripe']['T']['partial_gt'],1)

    def test_empty_changes_are_not_accuracy(self):
        item,p,n,c=benchmark()
        n['cars']=[]
        p['cars']=[]
        r=score(item,p,n)
        self.assertEqual(r['in']['B']['gt'],0)
        self.assertIsNone(f1(dict(hit=0,gt=0,pred=0)))
        self.assertIsNone(tiny(dict(tiny_hit=0,tiny_gt=0)))

    def test_wrong_decision_rejected(self):
        item,p,n,c=benchmark()
        r=score(item,p,n)
        item['decisions']['in']['T']=[]
        with self.assertRaises(ValueError):
            verify_saved(0,item,r,p,n,c,Counter())

    def test_sparse_decimal_boundaries(self):
        rng=np.random.default_rng(20261217)
        for _ in range(256):
            def random_boxes():
                nodes=rng.uniform(0,10,(rng.integers(0,16),4))
                nodes[:,2:]+=nodes[:,:2]+3
                return nodes
            a,b=random_boxes(),random_boxes()
            ix,un=graph(a,b)
            np.testing.assert_allclose(ix/un,overlap(a,b))
            for t in (.50,.75):
                self.assertEqual(size(ix/un>=t),len(match(overlap(a,b),t)))

    def test_interval_pairing(self):
        record=dict(B=[1,3,2],C=[1,3,2],T=[2,3,2])
        ci=intervals({g:[{'in':record,'out':record}]*2 for g in GROUPS})
        for g in GROUPS:
            self.assertAlmostEqual(ci[g]['in']['B']['lower'],.4)
            self.assertEqual(ci[g]['out']['C']['valid'],20000)


if __name__=='__main__':
    unittest.main()
