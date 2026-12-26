"""No references, camera data or inference required."""
from collections import Counter
from itertools import product
import unittest as t
import numpy as np
from metrics import add_photo, counts, cube, gates, public_score, site, timing
import lab
import geometry as g


class Counts(t.TestCase):
    def test_cancellation(self):
        r=counts([[1,2,3],[0,2,3]],[[2,2,2],[1,2,3]])
        self.assertEqual([r[k] for k in ('sum_only','joint','ae','change_hit','zero_predictions')],[1,0,3,1,1])
        self.assertEqual(r['n'],6)

    def test_signed(self):
        r=counts([[2],[3],[2],[4]],[[1],[3],[2],[2]])
        self.assertEqual((r['direction_hit'],r['change_hit'],r['stable_wrong']),(2,1,1))

    def test_edge_boundary(self):
        x=np.ones((124,3),int)
        x[30:]+=1
        r=site(x,x,lab.NAMES)
        self.assertEqual(r['all']['changes'],3)
        self.assertEqual(r['first30']['changes']+r['rest94']['changes'],0)

    def test_paired_interaction(self):
        y=np.zeros((2,3),int)
        scores={a+b+c:y+(a=='R')+3*(a=='R')*(b=='B')+2*(c=='N') for a,b,c in product('PR','SB','EN')}
        cube0=cube(scores,y,lab.NAMES)
        self.assertEqual(cube0['mean_contribution_mae'],dict(input=2.5,model=1.5,head=2.0))

    def test_p95(self):
        self.assertEqual(timing([500]*10+[501])['above500ms'],1)


class Public(t.TestCase):
    def test_cardinality_first(self):
        self.assertEqual(g.match(np.array([[1,.55],[.50,0]]),.5),{0:1,1:0})

    def test_duplicate(self):
        c=Counter()
        add_photo(c,2,1,np.ones((2,1)),None,set(),[],g.match)
        r=public_score(c)
        self.assertEqual((r['box50'],r['box50_fp'],r['box50_joint']),(1,1,0))
        self.assertNotIn('mask50',r)

    def test_empty(self):
        c=Counter()
        m=np.empty((0,0))
        add_photo(c,0,0,m,m,set(),[],g.match)
        r=public_score(c)
        self.assertEqual(r['box50_joint'],1)
        self.assertEqual(r['box50_nonempty_joint'],0)
        self.assertIsNone(r['box50_f1'])

    def test_counts_alone(self):
        c=Counter()
        add_photo(c,2,2,np.eye(2),np.array([[.8,.1],[.8,.2]]),{0,1},[(0,1)],g.match)
        r=public_score(c)
        self.assertEqual((r['exact'],r['mask75_joint'],r['mask75'],r['small_rate'],r['adjacent_hit']),(1,0,1,.5,0))

    def test_gate_all(self):
        y=np.zeros((124,3),int)
        one=site(y+1,y,lab.NAMES)
        perfect=site(y,y,lab.NAMES)
        data=dict(PSE=one,RSE=one,PSN=perfect,RSN=perfect,prior_D=perfect)
        pts={k:{'near20':1} for k in ('SN','SE','prior_D')}
        speed={k:{'SN':{'bundle_ms':{'p95':500}}} for k in ('R','P')}
        pub={'epfl':{k:{'box50_joint':1,'box50_f1':.6} for k in ('SE','SN')}}
        self.assertTrue(gates(data,pts,pub,speed,True)['eligible_before_audit'])
        pub['epfl']['SN']['box50_joint']=0
        self.assertFalse(gates(data,pts,pub,speed,True)['primary_pass'])


if __name__=='__main__':
    t.main()
