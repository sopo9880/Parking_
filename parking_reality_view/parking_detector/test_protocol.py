"""Small in-memory invariants, no labels or footage needed."""
import ast
from itertools import product
import unittest
from settings_local import HERE, np, METHODS
from scoring import report,match_iou,audit,difference
from detector_score import gates
from recount import counts
from transfer_score import transitions
from pklot import sample
from head_control import HEAD

A=np.array([[0.,0.,10.,10.],[20.,20.,30.,30.]])
ONLY=np.array([[0.,0.,10.,10.]])
NIL=np.empty((0,4))


class Protocol(unittest.TestCase):
    def test_maximum_cardinality_before_best(self):
        # Taking the strongest individual edge first would give only one hit.
        costs=np.array([[.99,.52],[.53,0]])
        self.assertEqual(match_iou(costs,.5),{0:1,1:0})

    def test_threshold_inclusive_empty_and_duplicate(self):
        half=np.array([[0,0,5,10]],float)
        for x,y,v in [(half,ONLY,1),(NIL,NIL,0),(NIL,ONLY,0),(ONLY,NIL,0),(A,ONLY,1)]:
            a,_=audit(x,y,(100,100),None)
            self.assertEqual(a['tp'],v)
            self.assertEqual(counts(x,y),(v,a['tp75']))
        d,_=audit(np.vstack((ONLY,ONLY)),A,(100,100),None)
        self.assertEqual((d['joint'],d['count_only'],d['repeat']),(0,1,1))

    def test_replacement_is_not_a_gain(self):
        a,ids=audit(ONLY,A,(100,100),None)
        b,other=audit(A[1:],A,(100,100),ids,{1})
        self.assertFalse(other&ids)
        z=report([dict(A=a,B=b)],'B')
        self.assertEqual((z['tp'],z['gained'],z['lost'],z['blind_recovered']),(1,1,1,1))
        self.assertEqual(z['precision'],1)
        self.assertEqual(z['recall'],.5)

    def test_size_and_edge_boundaries(self):
        gt=np.array([[100,100,132,132],[200,100,231,131],[0,0,100,100]],float)
        row,_=audit(gt,gt,(864,486),None)
        self.assertEqual((row['small_n'],row['medium_n'],row['large_n'],row['edge_n']),(1,1,1,1))

    def test_directions_not_sewn_across_cameras(self):
        y=[[1,11,7],[1,10,8],[2,10,7]]
        p=[[1,11,7],[2,9,9],[3,9,8]]
        s=transitions(p,y)
        self.assertEqual((s['n'],s['correct_sign'],s['exact_change'],s['spurious']),(6,4,2,1))
        self.assertEqual(s['increase']+s['decrease']+s['unchanged'],6)

    def test_separate_count_errors(self):
        a=difference([1,3],[2,2])
        self.assertEqual(a['mae'],1)
        self.assertEqual(a['signed'],0)
        self.assertEqual(a['exact'],0)

    def test_independent_position_count(self):
        rng=np.random.default_rng(37)
        for n,k in product([0,1,11,40],[0,1,9,40]):
            def boxes(j):
                start=rng.uniform(0,32,(j,2))
                return np.hstack([start,start+rng.uniform(2,32,(j,2))])
            x,y=boxes(n),boxes(k)
            z,_=audit(x,y,(100,100),None)
            self.assertEqual(counts(x,y),(z['tp'],z['tp75']))

    def test_camera_selection_not_part_of_ranking(self):
        groups={k:{} for k in ['cnr','ndis','pk_camera','epfl']}
        for ds in groups:
            for m in (*METHODS,HEAD):
                g= m!='A'
                groups[ds][m]=dict(mae=.8 if g else 1.,precision=.96,small_n=10,small_tp=8 if g else 7,
                        f1=.95 if g else .91,blind_recovered=1,lost=0)
        groups['epfl']['B']['mae']=1.08
        groups['ndis']['C']['lost']=1
        got=gates(groups)
        self.assertNotIn('B',got['eligible'])
        self.assertNotIn('C',got['eligible'])
        self.assertNotIn(HEAD,got['eligible'])
        self.assertIn('D',got['eligible'])

    def test_fixed_sample_keys(self):
        parts=sample(list(range(1500)),384)
        self.assertEqual(len(set(parts)),384)
        self.assertTrue(0<parts[0]<parts[-1]<1499)

    def test_isolation(self):
        for name in ['capture.py','direct.py','adapt.py','head_control.py','freeze.py','quality.py']:
            tree=ast.parse((HERE/name).read_text('utf8'))
            imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
            self.assertFalse(set(imports)&{'history','points','detector_score','transfer_score','annotations','parking_refs'})
            self.assertNotIn('sample_ground_truth.csv',ast.unparse(tree))
        tree=ast.parse((HERE/'adapt.py').read_text('utf8'))
        self.assertNotIn('site',ast.unparse(tree).lower())


if __name__=='__main__':
    unittest.main()
