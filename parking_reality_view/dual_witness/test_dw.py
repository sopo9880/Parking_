"""Synthetic-only unit tests. No cache or site data."""
import unittest
import numpy as np
import config_dw as conf
from witness import anchor, refine, propose, movers, raster, normal, clock, warp, Anchor, Candidate
from rig import sample, rectangle, truth
from score_dw import p95
from summary_dw import rank, pooled
from audit_dw import recheck_clock


def flow(lag=0,n=40,step=.8,origin=0):
    t=np.arange(n)
    return np.c_[t+lag,origin+t*step,t*0,t*0+step,t*0,t*0+3]


def toy():
    centers=np.random.default_rng(52).uniform([-25,-16],[25,16],(48,2))
    q=centers[:,None,:]+np.array([[-2.35,-1],[2.35,-1],[2.35,1],[-2.35,1]])
    return np.broadcast_to(centers,(1210,len(centers),2)),q


class Geometry(unittest.TestCase):
    def setUp(self):
        self.x=toy()[0][0]
        self.a=Anchor(np.eye(3),self.x)

    def test_grid_exact(self):
        self.assertAlmostEqual(p95(np.eye(3),(-20,20,2,12)),0)

    def test_fixed_error(self):
        self.assertAlmostEqual(p95(np.array([[1,0,3],[0,1,4],[0,0,1]]),(-7,7,-8,8)),5)

    def test_bad_horizon(self):
        self.assertEqual(p95(np.array([[1,0,3],[0,1,4],[1,0,1]]),(-7,7,-8,8)),1e6)
        with self.assertRaises(ValueError):
            warp(np.zeros((3,3)),np.zeros((2,2)))

    def test_reflection_abstains(self):
        self.assertIsNone(refine(self.x,self.x*[-1.,1.],np.diag([-1,1,1])))

    def test_raster(self):
        a=np.diag([2.,3.,1.])
        b=np.diag([.5,1.,1.])
        c=Candidate(np.eye(3),12,1.,0)
        np.testing.assert_allclose(raster(Anchor(a,None),Anchor(b,None),c),np.diag([4.,3.,1.]))

    def test_missing(self):
        self.assertIsNone(anchor(np.empty((0,4,2)),np.empty(0),np.empty((0,2))))
        self.assertIsNone(propose(self.a,None))
        self.assertIsNone(raster(None,None,None))

    def test_no_spread(self):
        x=self.x*[1,0]
        self.assertIsNone(refine(x,x,np.eye(3)))

    def test_minimum(self):
        self.assertIsNone(refine(self.x[:10],self.x,np.eye(3)))

    def test_order(self):
        H=np.array([[-1,0,23],[0,-1.,7],[0,0,1]])
        b=Anchor(np.eye(3),warp(H,self.x)[::-1])
        c=propose(self.a,b)
        np.testing.assert_allclose(warp(c.matrix,self.x),b.still[::-1],atol=1e-9)

    def test_perspective(self):
        H=np.array([[1,0,2],[0,1.,3],[.002,-.001,1]])
        b=warp(H,self.x)
        c=refine(self.x,b,H)
        self.assertLess(np.max(abs(warp(c.matrix,self.x)-b)),.03)


class Times(unittest.TestCase):
    def setUp(self):
        self.h=Candidate(np.eye(3),20,10,0)

    def test_positive(self):
        for shift in [-10,-9,-1,0,1,6,10]:
            c=clock(self.h,flow(),flow(shift))
            self.assertTrue(c.ok)
            self.assertEqual(c.lag,shift)

    def test_direction(self):
        b=flow()
        b[:,3]*=-1
        self.assertFalse(clock(self.h,flow(),b).ok)

    def test_uncertain_peak(self):
        self.assertFalse(clock(self.h,flow(step=.02),flow(step=.02)).ok)

    def test_sparse(self):
        self.assertFalse(clock(self.h,flow(n=9),flow(n=9)).ok)

    def test_far_away(self):
        self.assertFalse(clock(self.h,flow(),flow(origin=25)).ok)

    def test_missing(self):
        self.assertFalse(clock(None,flow(),flow()).ok)
        self.assertFalse(clock(self.h,flow(),flow(n=0)).ok)

    def test_dedup(self):
        a=np.repeat(flow(0,5),5,axis=0)
        self.assertEqual(clock(self.h,a,a).hits,5)
        self.assertFalse(clock(self.h,a,a).ok)

    def test_bruteforce(self):
        for j in range(-11,12):
            b=flow(j,30,step=.7)
            c=clock(self.h,flow(),b)
            self.assertEqual((c.lag,c.hits,c.span,round(c.peak*1000),round(c.competitor*1000),c.pairs,int(c.ok)),
                             recheck_clock(self.h.matrix,flow(),b))

    def test_stationary(self):
        self.assertEqual(len(movers(Anchor(np.eye(3),None),np.arange(20),np.ones((20,2)))),0)

    def test_speed(self):
        a=flow()
        self.assertGreater(len(movers(Anchor(np.eye(3),None),a[:,0].astype(int),a[:,1:3])),20)

    def test_zero_vector(self):
        self.assertTrue(np.isfinite(normal(np.zeros((3,2)))).all())


class Controls(unittest.TestCase):
    def test_bounds(self):
        for k in range(3):
            a,b,c=rectangle(toy()[1],k)
            self.assertTrue(a[1]<c[0] and a[1]>b[0] and b[1]>c[0])

    def test_independent(self):
        x,q=toy()
        a,b=[sample(x,q,4,1,i,windows=((0,1),)) for i in range(2)]
        self.assertFalse(np.array_equal(a[0].marks,b[0].marks))
        self.assertLessEqual(abs(truth(a[0],b[0])[1]),10)
        self.assertEqual(a[1][0][1].shape[1],2)

    def test_determinism(self):
        x,q=toy()
        a,b=[sample(x,q,4,1,0,windows=((0,1),)) for _ in range(2)]
        np.testing.assert_equal(a[1][0][1],b[1][0][1])

    def test_no_other_date_in_dev(self):
        self.assertEqual(len(set(sum(conf.SPLIT.values(),()))),17)

    def test_tie_handling(self):
        a=dict(accept=1,fit=1,mass=50,geo=1,ref=2,lag=2,links=1,hits=15)
        r=[('near',a),('replay',dict(a,accept=0,ref=-468))]
        self.assertEqual(rank(r),dict(requested=1,low=0,high=1))
        self.assertEqual(rank(r),rank(r[::-1]))

    def test_no_lag_is_not_ref(self):
        a=dict(accept=1,fit=1,mass=50,geo=1,ref=2,lag=2,links=1,hits=15)
        m=pooled([('near',a),('apart',dict(a,geo=0))])
        self.assertEqual(m['Z']['near']['good'],0)
        self.assertEqual(m['W']['near']['good'],1)
        self.assertEqual(m['W']['apart']['bad'],1)

    def test_unknown_remains(self):
        a=dict(accept=0,fit=1,mass=50,geo=1,ref=0,lag=0,links=0,hits=0)
        self.assertEqual(pooled([('near',a)])['W']['near']['unconfirmed'],1)


if __name__=='__main__':
    unittest.main()
