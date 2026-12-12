"""Tests use small numeric arrays only; no media, GT archives or GPU are required."""
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import cv2 as cv

import align as alg
from validation import all_shifts, correct
from site_trial import contact, line_distance, varied
from public_score import accepted, reduce_triplets
from parking_infer import (box_iou, graph, locations, observe, residual,
                           matrix, mutual, max_statistic, N_SHUFFLE, SEED)
from parking_groups import align_times, keep, snapshot
from parking_refs import match
from decomposition import split
from three import fit, infer, save_local, day_permutations, validate, DAYS


class Geometry(unittest.TestCase):
    def test_input_rejects_id(self):
        for a in ([[1,2,3]], [[1,float('nan')]], [1,2]):
            with self.assertRaises(ValueError):alg.xy(a)

    def test_no_out_of_time_matching(self):
        samples=[np.array([[.1,.4]])]*10
        s=alg.prepare(samples,2)
        for k,d in [(0,-1),(9,1)]:
            with self.assertRaises(ValueError):alg.pairs(s,s,[k],d)
        for hz in [2,5]:
            t=alg.grid(hz*30,hz)
            self.assertGreaterEqual(t[0]-hz*2,hz)
            self.assertLess(t[-1]+hz*2,30*hz)

    def test_no_lag_evidence_does_not_mean_sync(self):
        s=[alg.EMPTY for _ in range(64)]
        m=alg.train(s,s,2,range(-4,5))
        self.assertIsNone(m['H'])
        self.assertEqual(m['gap'],0)
        self.assertFalse(m['ok'])

    def test_degenerate(self):
        a=np.c_[np.arange(20)/80,np.arange(20)/80]
        table=alg.Candidates(a,a,np.arange(len(a)),np.ones(len(a)),[],len(a))
        self.assertIsNone(alg.fit(table))

    def test_perspective_roundtrip_is_not_a_score(self):
        a=np.array([[0.,0.],[.1,.4],[.22,.5]])
        h=np.array([[.75,0,.1],[0,.6,.03],[0.,0.,1.]])
        b=a*[.75,.6]+[.1,.03]
        np.testing.assert_allclose(alg.errors(a,b,h),0,atol=1.e-14)
        self.assertGreater(alg.errors(a,b,np.eye(3)).min(),0)

    def test_contact_is_normalized_by_width(self):
        a=[[10,10,110,160,.59,2]]
        b=[[24,10,124,160,.59,2]]
        np.testing.assert_allclose(contact(a,b),np.array([[74,160]])/864)
        for k,v in [(5,7),(3,485)]:
            x=np.array(b);x[0,k]=v
            self.assertFalse(len(contact(a,x)))

    def test_each_box_at_most_once(self):
        a=np.array([[0.,0.],[.01,.01]])
        b=np.array([[0.,0.]])
        x,y=alg.link(a,b,np.eye(3))
        self.assertEqual((x.tolist(),y.tolist()),([0],[0]))

    def test_circular_scores_are_exact(self):
        rng=np.random.default_rng(44060)
        n=27
        x=[rng.normal([.6,.34],.024,(int(rng.integers(4)),2)) for _ in range(n)]
        y=[rng.normal([.6,.34],.024,(int(rng.integers(4)),2)) for _ in range(n)]
        stamp=lambda z:np.repeat(np.arange(n),list(map(len,z)))
        h=np.eye(3)
        sc,events,_,_=all_shifts(np.vstack(x),np.vstack(y),stamp(x),stamp(y),h,n)
        for k in range(n):
            matches=0
            total=0.
            for i,a in enumerate(x):
                b=y[(i+k)%n]
                u,v=alg.link(a,b,h)
                total+=alg.weights(alg.errors(a[u],b[v],h)).sum()
                matches+=bool(len(u))
            self.assertAlmostEqual(total/n,sc[k])
            self.assertEqual(matches,events[k])

    def test_holm_support_matters(self):
        r=[dict(p=p,considered=True,matched_frames=t,blocks=n,max_block_share=m)
           for p,t,n,m in [(.001,3,3,.34),(.002,24,5,.25),(.05,28,6,.60)]]
        correct(r)
        self.assertEqual([v['pass_time'] for v in r],[False,True,False])
        self.assertAlmostEqual(r[0]['holm'],.003)

    def test_structure_support(self):
        p=np.array([[[0,0],[20,0]],[[1,40],[3,0]],[[0,0],[0,42]]],float)
        self.assertTrue(varied(p))
        self.assertTrue(np.diag(line_distance(p,p[:,::-1])).all())
        self.assertFalse(line_distance(p,p+250).any())
        self.assertFalse(varied(p[:2]))


class Counting(unittest.TestCase):
    def test_pair_chain_triangle_repeat(self):
        a,b,c=(0,0),(1,1),(2,2)
        self.assertEqual(accepted([(a,b)])[1:],(1,0))
        self.assertEqual(accepted([(a,b),(b,c)])[1:],(0,1))
        self.assertEqual(accepted([(a,b),(b,c),(c,a)])[1:],(2,0))
        self.assertEqual(accepted([(a,b),(b,(0,1))])[1:],(0,1))

    def test_right_count_wrong_identity(self):
        labels=[[np.array(x)] for x in [[7],[7],[3]]]
        preds={p:{m:{} for m in 'BCDE'} for p in combinations(range(3),2)}
        preds[0,2]['B'][0]=[((0,0),(2,0))]
        x=reduce_triplets(labels,preds)['B']
        self.assertEqual(x['exact'],1)
        self.assertEqual(x['wrong_when_exact'],1)
        self.assertEqual(x['all_right'],0)

    def test_position_graph_sparse_iou(self):
        rng=np.random.default_rng(101)
        p=rng.random((501,2))*.75
        q=np.c_[p,p+rng.uniform(.01,.25,p.shape)]
        np.testing.assert_array_equal(graph(q).toarray()>0,box_iou(q[:,None],q[None])>=.5)

    def test_one_day_is_not_three_visits(self):
        box=[.2,.3,.3,.4]
        data=[dict(day=0,boxes=[box]) for _ in range(9)]
        self.assertFalse(len(locations(data)))
        data+=[dict(day=1,boxes=[box]),dict(day=2,boxes=[box])]
        self.assertEqual(len(locations(data)),1)
        self.assertEqual(len(observe([box]*2,np.array([box]))),1)
        self.assertEqual(len(observe([],np.empty((0,4)))),0)

    def test_no_false_confidence_on_tie(self):
        self.assertFalse(mutual(np.ones((3,5))).any())
        self.assertFalse(mutual(np.zeros((2,2))).any())
        self.assertFalse(mutual(np.empty((0,3))).any())

    def test_missing_is_not_empty(self):
        valid=np.array([[True],[False],[True]])
        x=np.array([[[1.,0.]],[[0.,0.]],[[0.,1.]]])
        z=residual(x,valid)
        self.assertTrue((z[1]==0).all())
        np.testing.assert_allclose(z[0],-z[2])

    def test_permutations_match_batch(self):
        rng=np.random.default_rng(SEED)
        for c in range(1,10):
            p=rng.random((N_SHUFFLE,DAYS)).argsort(axis=1)
            np.testing.assert_array_equal(p,day_permutations(c))

    def test_fast_null(self):
        rng=np.random.default_rng(13)
        a=rng.normal(size=(5,9,4));b=rng.normal(size=(5,9,3))
        x=rng.random((53,5)).argsort(axis=1)
        y=rng.random((53,5)).argsort(axis=1)
        expected=[matrix(a[i],b[j]).max() for i,j in zip(x,y)]
        np.testing.assert_allclose(max_statistic(a,b,x,y),expected,atol=1e-10)

    def test_one_camera_one_timestamp(self):
        v=list(align_times([2,5,35],[5,8,31],[5,9,31]))
        self.assertIn((5,5,5),v)
        self.assertTrue(all(max(z)-min(z)<=5 for z in v))
        for c in zip(*v):self.assertEqual(len(set(c)),len(v))

    def test_snapshot_with_one_missing(self):
        a,b,c=(1,0),(2,1),(3,2)
        links=list(combinations([a,b,c],2))
        self.assertEqual(snapshot({a,c},links)['count'],1)
        self.assertEqual(snapshot({a},links)['count'],1)
        self.assertEqual(snapshot({a,b,c},links)['count'],1)

    def test_eval_patches_not_ground_truth_ids(self):
        patches={2:np.array([0,0,.5,.6]),3:np.array([.2,0,.5,.6])}
        p,s,detail=match([[.2,.1,.5,.3]],patches)
        self.assertEqual(len(p),1)
        self.assertFalse(s)
        self.assertEqual(detail['ambiguous_candidates'],1)

    def test_error_decomposition(self):
        a,b,c=(1,0),(2,1),(3,2)
        row=dict(active=[a,b,c],local=3,guarded=snapshot({a,b,c},list(combinations([a,b,c],2))))
        q=split(row,[{11:1,12:1}],{1:{0:11},2:{1:12},3:{}},'guarded')
        self.assertEqual(q['collapsed_different'],1)
        self.assertEqual(q['unverified_collapse'],1)
        self.assertEqual(q['known_count'],1)

    def test_input_missing_day_label_injection_and_reuse(self):
        r=[dict(cam=i,day='2022-01-04',minute=7,boxes=[[.1,.3,.2,.5]]) for i in [1,2,3]]
        m=fit(r)
        self.assertEqual(m['stamp'],'insufficient_dates')
        q=infer(m,r)
        self.assertEqual(q['raw_box_sum'],3)
        for key in ('unique_vehicles','facility_total','physical_xy','candidate_location_count'):
            self.assertIsNone(q[key])
        for x in [r+r,[dict(r[0],occupancy=1)],[dict(r[0],boxes=[[-1,.3,.4,.5]])]]:
            with self.assertRaises(ValueError):validate(x)

    def test_training_does_not_use_later_rows(self):
        r=[dict(cam=i,day=(date(2025,1,1)+timedelta(days=d)).isoformat(),minute=360,boxes=[])
           for d in range(16) for i in [1,2,3]]
        m=fit(r[:-3])
        rest=[dict(x,boxes=[[.1,.3,.2,.5]]) for x in r[-3:]]
        self.assertEqual(m,fit(r[:-3]+rest))
        with self.assertRaises(ValueError):infer(m,r[:3])
        self.assertEqual(infer(m,[*rest[:2],dict(rest[2],minute=366)])['status'],'asynchronous')
        with TemporaryDirectory() as d:
            p=Path(d)/'t.json'
            save_local(p,m)
            with self.assertRaises(FileExistsError):save_local(p,m)


if __name__=='__main__':unittest.main()
