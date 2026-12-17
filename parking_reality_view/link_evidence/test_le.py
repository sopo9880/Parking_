"""Generated shapes only. No model loading, photo access or CUDA required."""
import unittest
import numpy as np
import records  # load the isolated source path and network guard
from observer import Reader, crop, patches, local_correlation, request, compare, accept, init
from associate import rects, match
from diagnosis import init as diag, score, check
from trial import view, full, calibrate
from witness import signals
from transfer_le import policies
from stats_le import values, paired
import torch

BOX = [20, 20, 60, 55]
NEXT = [68, 24, 98, 56]
TINY = [30, 30, 45, 45]
BAD = [8, 8, 18, 18]
CUT = dict(P=.30, N=.95, S=.75)


def obs(*examples, zone=(0, 0, 100, 100)):
    return dict(zone=zone, cars=[[l,t,r-l,b-t,tag,(r-l)*(b-t)] for tag,(l,t,r,b) in examples])


def decision(a,b,z=None, value=.9):
    req = request(a,b,z)
    return {k:[[i,value,value,value] for i in q] for k,q in req.items()}


def trial(a,b,x,y,z=None,t=None,value=.9):
    data = rects(a), rects(b), (None if z is None else rects(z))
    return view(data,(x,y,t),decision(*data,value))


class Geometry(unittest.TestCase):
    def test_cardinality_beats_weight(self):
        matrix = np.array([[.99,.5],[.5,.49]])
        self.assertEqual(match(matrix, .5), {0:1,1:0})

    def test_cut_inclusive(self):
        self.assertEqual(match(np.array([[.30]]),.30), {0:0})

    def test_empty(self):
        self.assertEqual(request(rects([]),rects([])),dict(old=[],now=[],past=[]))

    def test_invalid(self):
        for x in ([10,2,9,10], [1,np.nan,9,10], [0,0,0,1]):
            with self.assertRaises(ValueError):
                rects([x])

    def test_existing_match_kept(self):
        self.assertEqual(request(rects([BOX]),rects([BOX]))['old'], [])

    def test_duplicate_anchor(self):
        self.assertEqual(request(rects([BOX,BOX]),rects([]))['old'], [0])

    def test_duplicate_after_consumption(self):
        self.assertEqual(request(rects([BOX]),rects([BOX,BOX]))['now'], [])

    def test_future_not_used_in_current(self):
        a,b = rects([BOX]),rects([NEXT])
        for key in ('old','now'):
            self.assertEqual(request(a,b)[key], request(a,b,rects([BOX]))[key])

    def test_history_exclusion(self):
        self.assertEqual(request(rects([BOX]),rects([NEXT]),rects([BOX,NEXT,BAD]))['past'], [2])

    def test_norm(self):
        zero = np.zeros((120,120,3),np.uint8)
        zero[20:40,30:45,0] = 200
        samples = patches(zero,zero,[BOX,NEXT])
        self.assertAlmostEqual(local_correlation(samples)[0], 1., places=5)
        self.assertAlmostEqual(local_correlation(samples)[1], .5, places=5)

    def test_crop_color(self):
        img = np.full((60,60,3), [4,20,90], np.uint8)
        rgb = crop(img,BOX)
        self.assertEqual(rgb.shape,(48,48,3))
        np.testing.assert_array_equal(rgb[0,0], [90,20,4])

    def test_bad_bounds(self):
        with self.assertRaises(ValueError):
            crop(np.zeros((50,50,3), np.uint8), BOX)

    def test_threshold(self):
        self.assertEqual(accept([[1,.1,.1,.3]], 'P', CUT), {1})

    def test_baseline(self):
        self.assertEqual(accept([[1,1.,1.,1.]], 'B', CUT), set())


class Score(unittest.TestCase):
    def setUp(self):
        self.a = obs((4, BOX))
        self.b = obs((9, BOX))

    def test_old_only(self):
        s = full(trial([BOX], [], self.a, self.a), CUT)
        self.assertEqual((s['gt'],s['P_hit'],s['B_out_pred'],s['P_out_pred']), (1,1,1,0))

    def test_now_only(self):
        s = full(trial([], [BOX], self.a, self.a), CUT)
        self.assertEqual((s['gt'],s['P_now'],s['B_in_pred'],s['P_in_pred']), (1,1,1,0))

    def test_ref_different(self):
        s = full(trial([BOX],[],self.a,self.b), CUT)
        self.assertEqual((s['gt'],s['P_changed'],s['P_hit'],s['B_out_hit'],s['P_out_hit']), (0,1,0,1,0))

    def test_not_a_new_gap(self):
        s = full(trial([BOX],[NEXT],self.a,obs((4,NEXT))), CUT)
        self.assertEqual((s['gt'],s['P_redundant'],s['P_hit']), (0,2,0))

    def test_true_changes(self):
        s = full(trial([BOX],[NEXT],self.a,obs((5,NEXT))), CUT)
        self.assertEqual((s['P_changed'],s['B_out_hit'],s['B_in_hit']), (2,1,1))

    def test_location_lost(self):
        s = full(trial([BOX],[],self.a,obs((4,NEXT))), CUT)
        self.assertEqual((s['gt'],s['P_misplaced'],s['P_hit']), (1,1,0))

    def test_history_hit(self):
        s = full(trial([],[],self.a,self.a,[BOX],self.a), CUT)
        self.assertEqual((s['gt'],s['P_history_hit'],s['history_gt'],s['P_hit']), (0,1,1,0))

    def test_expired(self):
        s = full(trial([],[],self.a,obs(),[BOX],self.a), CUT)
        self.assertEqual((s['history_gt'],s['P_history_stale']), (0,1))

    def test_missing_anchor(self):
        s = full(trial([BAD],[],self.a,self.a), CUT)
        self.assertEqual((s['P_bad_anchor'],s['both_missing']), (1,1))

    def test_invalid_ids(self):
        for target in (obs((2,BOX),(2,NEXT)), obs((0,BOX)), obs((None,BOX))):
            self.assertEqual(full(trial([BOX],[],self.a,target),CUT)['skip'], 1)

    def test_scope_only_one_side(self):
        q = obs(zone=[60,60,20,20])
        s = full(trial([BOX],[],self.a,q), CUT)
        self.assertEqual((s['P_pred'],s['B_out_hit'],s['P_out_hit']), (0,1,0))

    def test_small(self):
        r = obs((3,TINY))
        s = full(trial([TINY],[],r,r), CUT)
        self.assertEqual((s['gt'],s['P_small']), (1,1))

    def test_empty_denominators(self):
        s = full(trial([],[],obs(),obs()), CUT)
        self.assertIsNone(values(s,'P')['precision'])
        self.assertIsNone(values(s,'B','in')['f1'])

    def test_tie_break(self):
        d = calibrate([trial([BOX],[],self.a,self.a,value=.80)])
        self.assertEqual(set(d['cut'].values()), {.8})

    def test_diagnostic_ambiguity(self):
        r = diag()
        score([BOX,BOX],[BOX],(self.a,self.a),[r])
        check(r)
        self.assertEqual(r['all']['ambiguous'], 1)

    def test_gaps_vs_broken(self):
        r = diag()
        score([BOX],[NEXT],(self.a,obs((4,NEXT))),[r])
        check(r)
        self.assertEqual((r['all']['broken'],r['all']['neither']), (1,0))

    def test_one_to_one(self):
        r = diag()
        same = obs((1,BOX),(2,BOX))
        score([BOX],[BOX],(same,same),[r])
        check(r)
        self.assertEqual((r['all']['same'],r['all']['conflict']), (2,2))


class Methods(unittest.TestCase):
    def test_static_ignores_reference(self):
        init()
        r = Reader('S').eval()
        b = torch.rand((1,2,48,48,3))
        y = r(b)
        b[:,0] = 0
        torch.testing.assert_close(y,r(b), rtol=0, atol=0)

    def test_empty_inputs(self):
        z = np.zeros((100,100,3),np.uint8)
        actual = compare(z,z,None,rects([]),rects([]),None,{})
        self.assertEqual(actual,dict(old=[],now=[],past=[]))

    def test_compare_shape(self):
        init()
        ref = np.zeros((100,100,3),np.uint8)
        models = {arm:Reader(arm).eval() for arm in ('S','P')}
        r = compare(ref,ref,ref,rects([BOX]),rects([]),rects([NEXT]),models)
        self.assertEqual(len(r['past']),1)
        self.assertEqual(len(r['old'][0]),4)

    def test_transfer_boolean(self):
        a, b = rects([BOX]), rects([])
        for source in (False,True):
            for target in (False,True):
                for confirmed in (False,True):
                    ah, bh = a if source else b, a if target else b
                    choices = policies(a,b,ah,bh,decision(a,b,value=float(confirmed)),CUT)
                    self.assertEqual(bool(choices['L']['old']), target or (source and confirmed))
                    self.assertEqual(bool(choices['W']['old']), target or confirmed)
                    self.assertEqual(bool(choices['H']['old']), target)

    def test_reserved_witness(self):
        a = rects([BOX])
        b = rects([[42,20,82,55]])
        ha = rects([])
        hb = rects([[30,20,70,55]])
        d = decision(a,b)
        self.assertTrue(d['old'])
        s = signals(a,b,ha,hb,d,CUT)
        self.assertFalse(s['H']['old'])

    def test_bad_query(self):
        a,b = rects([BOX]), rects([])
        with self.assertRaises(ValueError):
            view((a,b,None), (obs(),obs(),None), dict(old=[],now=[],past=[]))

    def test_pair_bootstrap(self):
        a = full(trial([BOX],[],obs((1,BOX)),obs((1,BOX))),CUT)
        q = paired([a, a])
        self.assertEqual(q['P-K']['n'], 20000)
        self.assertEqual(q['P-K']['low'], 0.)
        self.assertEqual(q['in']['n'], 0)


if __name__ == '__main__':
    unittest.main()
