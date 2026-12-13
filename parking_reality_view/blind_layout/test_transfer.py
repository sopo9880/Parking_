import unittest
import numpy as np
from extend import supplement, snapshot, build, edge_set
from temporal_fit import bridge, map_inside, analyze, correspondence
from three import VERSION, validate
from test_layout import generated
from measure import validate_groups, regression
from verify_layout import calculate, components
from instance_pairs import indicators


def sample(day='2025-03-13'):
    return [dict(cam=i,day=day,minute=100,boxes=[[.12,.25,.24,.5]]) for i in (1,2,3)]


def mock():
    return dict(source=dict(version=VERSION,views=[1,2,3],days=['2025-02-05'],
                     locations={str(i):[[.12,.25,.24,.5]] for i in (1,2,3)},
                     retained=[],stamp='candidate_location_only'),additional=[[[1,0],[2,0]]])


class CheckProjection(unittest.TestCase):
    def test_holdout(self):
        x,_,y=generated()
        links=[[i,i] for i in range(len(x))]
        r=analyze(x,y,links,'plane')
        self.assertTrue(r['eligible'])
        interior=[m['pair'][0] for m in r['holdouts'] if m['inside']]
        self.assertGreater(len(interior),4)
        n=interior[0]
        held=analyze(x,y,links[:n]+links[n+1:],'plane')
        self.assertEqual(held['proposed'],[[n,n]])
        self.assertTrue(all(m['strict'] for m in held['holdouts'] if m['inside']))

    def test_where_not_to_interpolate(self):
        x,_,y=generated()
        for mode in ('local','plane'):
            p=np.vstack([x,[0,0]])
            a=np.arange(len(x))
            loc,inside=map_inside(p,a,[len(x)],y,a,mode)
            self.assertFalse(inside[0])
            self.assertTrue(np.isnan(loc).all())
            self.assertIsNone(correspondence(x[:5]*0,y[:5],[[i,i] for i in range(5)],mode))

    def test_inconsistent_anchor(self):
        x,_,y=generated()
        links=[[i,i] for i in range(len(x))]
        y[[0,1]]=y[[1,0]]
        self.assertFalse(analyze(x,y,links,'plane')['eligible'])

    def test_transitive(self):
        a={(1,2):[[0,0]],(2,3):[],(1,3):[]}
        b={(1,2):[],(1,3):[],(2,3):[[0,0]]}
        self.assertEqual(bridge([1,2,3],a,b),([],1))
        b[1,3]=[[0,0]]
        proposed,n=bridge([1,2,3],a,b)
        self.assertEqual((len(proposed),n),(2,0))
        b[1,3]=[[0,1]]
        self.assertEqual(bridge([1,2,3],a,b),([],1))

    def test_sparse(self):
        self.assertEqual(supplement(mock()['source'],'bottom_plane'),([],0))
        self.assertRaises(ValueError,supplement,mock()['source'],'automatic')


class CheckSnapshot(unittest.TestCase):
    def test_one_day(self):
        m,_=build(sample())
        r=snapshot(m,sample())
        self.assertEqual(r['original']['status'],'insufficient_dates')
        self.assertIsNone(r['updated'])
        self.assertIsNone(r['facility_total'])
        self.assertEqual(m['additional'],[])

    def test_no_duplicate_or_label(self):
        rows=sample()
        self.assertRaises(ValueError,validate,rows+rows[:1])
        rows[0]['truth']=7
        self.assertRaises(ValueError,build,rows)

    def test_dated(self):
        rec=sample()
        rec[-1]['minute']+=6
        r=snapshot(mock(),rec)
        self.assertIsNone(r['updated'])
        self.assertEqual(r['original']['status'],'asynchronous')
        self.assertRaises(ValueError,snapshot,mock(),sample('2025-02-05'))
        self.assertRaises(ValueError,snapshot,mock(),sample()[:-1])

    def test_one_view_missing(self):
        r=snapshot(mock(),sample())
        self.assertEqual(r['incremental_locations_removed'],1)
        self.assertIsNone(r['physical_xy'])
        rows=sample()
        rows[1]['boxes']=[]
        z=snapshot(mock(),rows)
        self.assertEqual(z['incremental_locations_removed'],0)
        self.assertEqual(z['updated']['candidate_location_count'],2)
        self.assertIsNone(z['unique_vehicles'])

    def test_all_empty(self):
        rows=[dict(p,boxes=[]) for p in sample()]
        z=snapshot(mock(),rows)
        self.assertEqual(z['updated']['candidate_location_count'],0)
        self.assertIsNone(z['facility_total'])

    def test_not_a_facility(self):
        v=sample()
        v[0]['boxes']=[[.71,.23,.91,.62]]
        z=snapshot(mock(),v)
        self.assertEqual(z['updated']['unmatched_boxes'],1)
        self.assertEqual(z['updated']['candidate_location_count'],2)
        self.assertIsNone(z['updated']['unique_vehicles'])


class CheckScores(unittest.TestCase):
    def test_false_exact(self):
        refs=[[3,4],[3],[]]
        pred=dict(joins=[[[0,1],[1,0]]],raw=3,union=2,conflicts=[])
        result=validate_groups(refs,pred)
        self.assertEqual(result['wrong_but_count_exact'],1)
        self.assertEqual(result['wrong_id'],1)
        s=regression([1,2,2,1],[1,2,3,3])
        self.assertEqual(s['increase']['magnitude'],1)
        self.assertEqual(s['steady']['false_change'],1)

    def test_false_merge(self):
        groups=components([[1,0],[2,0],[3,0]],[[[1,0],[2,0]]])
        errors,diag=calculate(groups,{1:{0:0},2:{0:1},3:{0:1}},{0,1})
        self.assertEqual(errors,(0,0))
        self.assertEqual((diag['cancellation'],diag['duplicates'],diag['false_fusions']),(1,1,1))

    def test_require_closure(self):
        self.assertRaises(AssertionError,components,[[1,0],[2,0],[3,0]],[[[1,0],[2,0]],[[2,0],[3,0]]])
        self.assertEqual(edge_set([[[3,1],[1,5]]]),{((1,5),(3,1))})

    def test_two_proposals_one_label(self):
        boxes=np.asarray([[0,0,.2,.2],[0,0,.2,.2],[.6,.6,.8,.8]])
        result=indicators(boxes,(np.array([0,0,.5,.5]),boxes[:1]))
        self.assertEqual(sum(v[0] for v in result[:2]),1)
        self.assertIsNone(result[2])


if __name__=='__main__':
    unittest.main()
