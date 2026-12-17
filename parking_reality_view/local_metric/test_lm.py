"""Synthetic checks. Nothing here reads a research or camera file."""
import unittest
import numpy as np
from types import SimpleNamespace
from metric import fit,map_points,edges,displace
from data_lm import TEST,AM,PM
from scene_lm import project,sensor,stream,camera
from predict_lm import estimate,signs,MOTION,READ
from score_lm import windows,points,count
from audit_lm import join,check_metric,transform
from decision import metric,difference,fixed,quant,ratio


def lot():
    centers=np.array([(x,y) for x in range(-36,37,6) for y in range(-27,28,9)],float)
    bounds=np.array([[-2.35,-1],[2.35,-1],[2.35,1],[-2.35,1]])
    return centers[:,None]+bounds


def distorted():
    return np.array([[6.,.7,100.],[.8,-4.,500.],[.001,.004,1.]])


def recover(h,source):
    p=source.mean(axis=1)
    z=map_points(h,project(distorted(),p))
    return np.linalg.norm(z[1:]-z[0],axis=1)/np.linalg.norm(p[1:]-p[0],axis=1)


class Geometry(unittest.TestCase):
    def test_exact_plane(self):
        q=lot()
        h=fit(project(distorted(),q))
        np.testing.assert_allclose(recover(h,q),1,atol=2e-8)

    def test_affine_is_not_projective(self):
        q=lot()
        h=fit(project(distorted(),q),"A")
        self.assertGreater(float(np.max(np.abs(recover(h,q)-1.))),.06)

    def test_relabel(self):
        q=project(distorted(),lot())
        h=fit(np.roll(q[::-1],2,axis=1))
        np.testing.assert_allclose(recover(h,lot()),1,atol=2e-8)

    def test_readout_change(self):
        g=np.array([[.4,.32,112],[.04,1.45,521],[0,0,1.]])
        q=lot()
        x=project(g@distorted(),q)
        p=map_points(fit(x),x)
        np.testing.assert_allclose(np.linalg.norm(p[:,1]-p[:,0],axis=1),4.7,atol=1e-7)

    def test_nonidentifiability(self):
        q=lot()
        other=distorted()@np.diag([.8,.8,1.])
        np.testing.assert_allclose(project(other,q*1.25),project(distorted(),q),atol=1e-10)
        self.assertFalse(np.allclose(q*1.25,q))

    def test_global_size(self):
        q=lot()
        r=project(np.diag([6.,6.,1.]),q)
        big=r.mean(1,keepdims=True)+1.2*(r-r.mean(1,keepdims=True))
        z=map_points(fit(big),r)
        np.testing.assert_allclose(np.linalg.norm(z[:,1]-z[:,0],axis=1),4.7/1.2,atol=1e-7)

    def test_shuffle(self):
        q=project(distorted(),lot())
        a,b=edges(q)
        r=displace(q)
        x,y=edges(r)
        np.testing.assert_allclose(a,x)
        np.testing.assert_allclose(b,y)
        self.assertFalse(np.array_equal(q,r))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit(np.ones((3,2)))
        with self.assertRaises(ValueError):
            fit(np.full((12,4,2),np.nan))
        with self.assertRaises(ValueError):
            fit(lot(),"none")

    def test_no_support(self):
        q=lot()
        self.assertIsNone(fit(q[:11]))
        self.assertIsNone(fit(q[::7]))
        self.assertIsNone(fit(np.zeros_like(q)))
        self.assertTrue(np.isnan(map_points(None,q)).all())

    def test_horizon(self):
        x=np.array([[0,0],[0,-1],[0,-2.]])
        h=np.array([[1.,0,0],[0,1,0],[0,1,1]])
        self.assertTrue(np.isnan(map_points(h,x)[1:]).all())
        np.testing.assert_allclose(map_points(h,x),transform(h,x),equal_nan=True)

    def test_invariance(self):
        h=distorted()
        q=lot()
        p=np.roll(project(h,q),2,axis=1)
        x=map_points(fit(p),p)
        np.testing.assert_allclose(np.linalg.norm(x[:,2]-x[:,1],axis=1),2.,atol=1e-7)

    def test_sensor(self):
        q=lot()
        h=distorted()
        self.assertTrue(np.array_equal(sensor(q,h,1),sensor(q,h,1)))
        self.assertEqual(len(sensor(q,h,1,"few")),5)
        self.assertIsNone(fit(sensor(q,h,1,"few")))
        self.assertEqual(len(sensor(q,h,1,"clean")),len(q))

    def test_lens(self):
        x=np.tile(lot().mean(1)[None],(75,1,1))
        s=SimpleNamespace(x=x)
        views=[]
        for v in ("N","B","C","X"):
            t,p,c=stream(s,15,v)
            true=project(camera(s,v),x[t,c])
            self.assertLess(np.median(np.linalg.norm(true-p,axis=-1)),1.)
            views.append(set(zip(t,c)))
        self.assertTrue(all(group==views[0] for group in views))

    def test_data_not_used_after_warmup(self):
        arr=lot()
        h=distorted()
        points=project(h,arr.mean(1))
        t=np.arange(70).repeat(len(arr))
        x=np.tile(points,(70,1))
        panels={k:sensor(arr,h,1,k) for k in
            ("base","clean","sparse","half","scrambled","bias","severe","few")}
        pre=estimate(t,x,panels)
        x[t>=50]=0.
        post=estimate(t,x,panels)
        for k in pre:
            self.assertTrue(np.array_equal(pre[k],post[k]))


class Separation(unittest.TestCase):
    def setup_observations(self):
        x=np.zeros((91,4,2))
        x[:,0,0]=np.arange(91)*.2
        x[:10,1]=np.nan
        x[:,1,1]=np.arange(91)*.3
        x[:10,2]=np.nan
        x[:,2,0]=np.arange(91)*.08
        x[60,2]=np.nan
        obj=SimpleNamespace(x=x,moving_pool=3)
        r,c=np.nonzero(np.isfinite(x[:,:,0]))
        s=(c!=1)|(r!=60)
        t,c=r[s],c[s]
        links=np.where((t>80)&(c==1),9,c)
        return obj,t,x[t,c],c,links

    def test_endpoint_denominator(self):
        pack=windows(*self.setup_observations())
        self.assertEqual(pack[-1],dict(opportunities=4,eligible=2,tracks=1,same=1,static=4))
        rows=points(np.eye(3),pack)
        self.assertEqual(rows["new"]["hit"],2)
        self.assertEqual(rows["vertical"]["hit"],2)
        self.assertEqual(rows["linked"]["hit"],1)
        self.assertEqual(rows["initial"]["hit"],4)

    def test_do_not_erase_missing(self):
        pack=windows(*self.setup_observations())
        rows=points(np.full((3,3),np.nan),pack)
        self.assertEqual(rows["new"]["n"],2)
        self.assertEqual(rows["new"]["finite"],0)
        self.assertIsNone(metric([rows["new"]])["p50"])
        self.assertEqual(metric([rows["new"]])["rate"],0)

    def test_crosscheck_join(self):
        raw,t,x,c,tr=self.setup_observations()
        pack=windows(raw,t,x,c,tr)
        other=join(raw.x[:,:3],t,x,c,tr,3,pack[-1])
        check_metric(np.eye(3),other,points(np.eye(3),pack))

    def test_tamper(self):
        raw,t,x,c,tr=self.setup_observations()
        pack=windows(raw,t,x,c,tr)
        other=join(raw.x[:,:3],t,x,c,tr,3,pack[-1])
        counts=points(np.eye(3),pack)
        counts["new"]["hit"]+=1
        with self.assertRaises(ValueError):
            check_metric(np.eye(3),other,counts)

    def test_strata(self):
        seq=fixed(TEST)
        self.assertEqual(len(seq),729)
        self.assertTrue(all(set(x[:3])<=set(AM) and set(x[3:])<=set(PM) for x in seq))
        terms={i:(3,4,1,4) for i in TEST}
        self.assertEqual(difference(terms)["lo"],.5)
        self.assertEqual(difference(terms)["min_loo"],.5)

    def test_thresholds(self):
        v=np.array([0.,.10,.20001,.2,.7])
        row=count(v,np.ones(5,bool),np.ones(5,bool),True)
        self.assertEqual((row["hit"],row["tight"],row["large"]),(3,2,1))
        self.assertEqual(metric([row])["p50"],.2)

    def test_no_evidence(self):
        self.assertIsNone(ratio(0,0))
        self.assertIsNone(quant([],0.1))
        self.assertIsNone(difference({i:(0,0,0,0) for i in TEST})["delta"])

    def test_frozen_abstention(self):
        t=np.arange(20)
        p=np.column_stack([t*2.,np.zeros(20)])
        q=signs(t,p,np.zeros(20,np.int32),{k:None for k in MOTION if k!="raw"})
        self.assertTrue(np.all(q[:,1:]==2))
        self.assertTrue(np.any(q[:,0]!=2))


if __name__=="__main__":
    unittest.main()
