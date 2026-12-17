import unittest
import numpy as np
from config_at import key, SCENES, METHODS, OPTIONS, TIMES, KINDS
from aisles import slices, links, trace, cover, medians
from measure_at import stations, positions, inside, prior_check
from audit_at import disk_grid, warp, samples
from judge_at import ratio, tally, summarize
from demo_at import toy


def sequence(count=81,step=.4):
    t=np.arange(count,dtype=np.int32)
    return t,np.stack([step*t,np.zeros(count)],axis=1)


class Evidence(unittest.TestCase):
    def test_stationary(self):
        t,p=sequence(step=0.)
        self.assertFalse(any(len(v) for v in slices(t,p)))

    def test_stopped(self):
        t,p=sequence()
        p[15:]=p[15]
        k,u,_=slices(t,p)
        self.assertGreater(len(k),0)
        self.assertEqual(len(u),0)

    def test_straight(self):
        t,p=sequence()
        k,u,d=slices(t,p)
        self.assertTrue(len(k)>len(u)>45)
        self.assertTrue(np.allclose(d,[1.,0.]))
        self.assertTrue(np.isin(u[:,0],k[:,0]).all())

    def test_endpoints(self):
        t,p=sequence()
        k,u,_=slices(t,p)
        self.assertEqual(cover(u,p[[0,40,-1]]).tolist(),[False,True,False])
        self.assertTrue(cover(k,p[[0,40,-1]]).all())

    def test_backward(self):
        t,p=sequence()
        _,u,d=slices(t,p[::-1])
        self.assertTrue(len(u)>0 and np.allclose(d,[-1.,0.]))

    def test_uturn(self):
        t,p=sequence()
        p[41:]=p[39::-1]
        k,u,_=slices(t,p)
        self.assertTrue(cover(k,p[40:41])[0])
        self.assertFalse(cover(u,p[40:41])[0])

    def test_bend(self):
        t,p=sequence()
        p[41:]=p[40]+p[1:41,::-1]
        k,u,_=slices(t,p)
        self.assertTrue(cover(k,p[40:41])[0])
        self.assertFalse(cover(u,p[40:41])[0])

    def test_anisotropy(self):
        t,p=sequence()
        rot=np.array([[.6,.8],[-.8,.6]])
        _,u,d=slices(t,p@rot)
        self.assertTrue(len(u)>0 and np.allclose(d,[.6,.8]))

    def test_unseen(self):
        t,p=sequence()
        k,u,_=slices(t[::2],p[::2])
        self.assertLessEqual(len(k),41)
        self.assertLessEqual(len(u),len(k))

    def test_unlinked(self):
        t,p=sequence()
        with self.assertRaises(ValueError):
            slices(t[::5],p[::5])

    def test_duplicate(self):
        t,p=sequence()
        t[8]=t[7]
        with self.assertRaises(ValueError):
            slices(t,p)

    def test_no_evidence(self):
        t,p=sequence()
        self.assertFalse(any(len(v) for v in trace(None,t,p,links(t,p),30).values()))

    def test_noisy(self):
        t,p=sequence()
        p[:]=np.random.default_rng(1).normal(size=p.shape)*.15
        self.assertFalse(len(slices(t,p)[1]))

    def test_stationary_cut(self):
        t,p=sequence()
        out=trace(np.eye(3),t,p,links(t,p),2)
        self.assertEqual(len(out['T']),0)

    def test_prefix(self):
        t,p=sequence()
        a=trace(np.eye(3),t,p,links(t,p),10)
        b=trace(np.eye(3),t[:50],p[:50],links(t[:50],p[:50]),10)
        for m in METHODS:
            self.assertTrue(np.array_equal(a[m],b[m]))

    def test_placebo(self):
        t,p=sequence()
        a=trace(np.eye(3),t,p,links(t,p),20)
        self.assertTrue(np.allclose(a['J']-a['T'],[0.,5.]))

    def test_demo(self):
        s=toy()
        self.assertTrue(s['K']['rest'] and not s['T']['rest'])
        self.assertTrue(0<len(s['T']['road'])<len(s['K']['road']))


class Geometry(unittest.TestCase):
    def test_support(self):
        g=np.array([[0.,0.],[5.,0.]])
        q=np.array([[0,2],[4,1],[0,-2.0001],[-2,0],[np.nan,0]])
        self.assertEqual(cover(g,q).tolist(),[True,True,False,True,False])
        self.assertTrue(np.array_equal(cover(g,q),disk_grid(g,q)))

    def test_empty_support(self):
        self.assertFalse(cover(np.empty((0,2)),np.zeros((4,2))).any())

    def test_random_counts(self):
        rng=np.random.default_rng(55)
        for size in (0,1,37,207):
            s=rng.normal(size=(size,2))*13.
            q=rng.normal(size=(1141,2))*12.
            self.assertTrue(np.array_equal(cover(s,q),disk_grid(s,q)))

    def test_nan(self):
        q=np.array([[1.,1.],[np.inf,0.]])
        self.assertEqual(disk_grid(q[:1],q).tolist(),[True,False])

    def test_pair(self):
        q=np.array([[0.,0.],[0.,4.6]])
        d=np.array([[1.,0.],[-1.,0.]])
        self.assertTrue(np.allclose(medians(q,d,np.arange(2)),[[0,2.3]]))

    def test_single_track(self):
        q=np.array([[0.,0.],[0.,4.6]])
        d=np.array([[1.,0.],[-1.,0.]])
        self.assertEqual(len(medians(q,d,np.zeros(2))),0)

    def test_orthogonal(self):
        q=np.array([[0.,0.],[0.,4.6]])
        self.assertFalse(len(medians(q,np.eye(2),np.arange(2))))

    def test_wrong_distance(self):
        d=np.array([[1.,0.],[-1.,0.]])
        for q in ([[0.,0.],[0.,6.]],[[0.,0.],[0.,1.]],[[0.,0.],[2.,3.]]):
            self.assertFalse(len(medians(np.asarray(q),d,np.arange(2))))

    def test_stations(self):
        q=np.array([[[0.,0.],[3.,0.]],[[1.,2.],[1.,2.]]])
        expected=np.array([[.5,0.],[1.5,0.],[2.5,0.],[1.,2.]])
        self.assertTrue(np.array_equal(stations(q),expected))

    def test_samples(self):
        class Fake:
            paths=[((1.,0.),(2.5,0.)),((2.,4.),(2.,4.))]
            blocks=[(0,(0.,2.),(2.,0.),2,2)]
        a,b=samples(Fake())
        self.assertTrue(np.allclose(a,stations(np.array(Fake.paths))))
        self.assertTrue(np.allclose(b,[[.5,1.5],[1.5,1.5],[.5,.5],[1.5,.5]]))

    def test_warp(self):
        q=np.array([[1.,2.],[2.,3.]])
        self.assertTrue(np.array_equal(warp(np.eye(3),q),q))
        self.assertTrue(np.isnan(warp(np.empty((0,3)),q)).all())

    def test_radius(self):
        centers=np.array([[0.,0.],[10.,0.]])
        xy=np.array([[0.,0.],[0.,0.],[10.,0.],[9.1,.9],[6.,0.]])
        size=np.full((2,2),2.)
        pos=positions(xy,np.array([True,False]),np.array([False,True]),centers,size,
                      np.array([[[6.,0.],[6.,0.]]]))
        self.assertEqual(pos,dict(pred=5,hit=1,natural=1,outside=1,lane=1))
        self.assertEqual(inside(xy,centers,size).tolist(),[0,1])

    def test_bad_prior(self):
        with self.assertRaises(ValueError):
            prior_check(dict(scope={'target':1}),dict(scope={'missing':3}))


def fake():
    routes={m:dict(road=48,cell=1,empty=1,evidence=50) for m in METHODS}
    routes['K'].update(road=64,cell=2)
    routes['J']['road']=33
    pos={m:dict(pred=120,hit=100,natural=8,lane=4,outside=5) for m in OPTIONS}
    pos['H'].update(hit=98,lane=2)
    return dict(scope=dict(road=100,cell=100,empty=50,target=110,natural=30,calibrated=1),
                routes=routes,positions=pos)


def decide(stage,row):
    records={str(i):{j:{key(k,s):row for k in KINDS for s in TIMES} for j in 'NBC'} for i in SCENES[stage]}
    return summarize(records,stage)['decision']


class Decisions(unittest.TestCase):
    def test_zero(self):
        self.assertIsNone(ratio(0,0))

    def test_no_transfer(self):
        row=fake()
        row['positions']['H']['hit']=96
        self.assertFalse(decide('repeat',row))

    def test_secondary(self):
        self.assertTrue(decide('repeat',fake()))

    def test_no_risk(self):
        row=fake()
        row['positions']['V']['lane']=0
        row['positions']['H']['lane']=0
        self.assertFalse(decide('repeat',row))

    def test_no_improvement(self):
        row=fake()
        row['routes']['T']['cell']=row['routes']['K']['cell']=0
        self.assertFalse(decide('test',row))

    def test_primary(self):
        row=fake()
        row['routes']['J']['road']=33
        self.assertTrue(decide('test',row))
        row['routes']['T']['road']=47
        self.assertFalse(decide('test',row))

    def test_weight(self):
        a=fake()
        b=fake()
        b['scope']['road']=500
        self.assertAlmostEqual(tally([a,b])['routes']['T']['coverage'],96/600)


if __name__=='__main__':
    unittest.main()
