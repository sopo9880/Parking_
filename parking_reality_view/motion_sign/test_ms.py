import itertools, json, os, unittest
from unittest.mock import patch
import numpy as np
from corpus import Scene, DEV, TEST, observe, fingerprint
from motion import (METHODS, Options, STILL, REVERSE, FORWARD, UNSURE, signs, votes,
                    associate, windows, infer)
from measure import true_events, measure, events, match, reference
from judge import metrics, quant, resamples


class Inference(unittest.TestCase):
    def test_dp_matches_all_binary_strings(self):
        rng=np.random.default_rng(731)
        for n in range(1,9):
            for _ in range(10):
                b=rng.normal(size=n)
                e=rng.normal(size=n-1)*3
                z=np.array(list(itertools.product([-1,1],repeat=n)))
                score=z@b+(z[:,:-1]*z[:,1:])@e
                m=[(max(score[z[:,j]==1])-max(score[z[:,j]==-1]))/2 for j in range(n)]
                np.testing.assert_allclose(votes(b,e),m,atol=1e-12)

    def test_no_motion(self):
        t=np.arange(120)
        x=np.tile([9.3,21.],(len(t),1))
        y=signs(t,x)
        self.assertFalse(y.any())

    def test_hold_tiny(self):
        t=np.arange(4)
        p=np.column_stack([t*9,t])
        self.assertTrue(np.all(signs(t,p)==STILL))

    def test_no_time_travel(self):
        t=np.arange(160)
        p=np.column_stack([t*.75,t*.05])
        p[63:,0]-=(t[63:]-63)*1.55
        k,y=infer(t,p)
        z=windows(t,p,k)
        for j,lag in enumerate([0,10,40]):
            cut=60+lag
            k2,_=infer(t[:cut],p[:cut])
            np.testing.assert_equal(k2,k[:cut])
            np.testing.assert_equal(windows(t[:cut],p[:cut],k2)[:60,j],z[:60,j])

    def test_cusp_and_turn(self):
        t=np.arange(94)
        x=np.r_[np.arange(50)*2.,np.full(9,98.),98.-np.arange(35)]
        p=np.column_stack([x,x*0])
        y=signs(t,p)
        i=METHODS.index("M")
        self.assertTrue(np.all(y[10:35,i]==FORWARD))
        self.assertTrue(np.all(y[65:80,i]==REVERSE))
        a=np.linspace(0,1.65*np.pi,len(t))
        curve=np.column_stack([np.sin(a),np.cos(a)])*23
        y=signs(t,curve)
        self.assertFalse(np.any(y[:,i]==REVERSE))
        self.assertTrue(np.any(y[:,METHODS.index("C")]==REVERSE))

    def test_same_observations_opposite_true_direction(self):
        # The two agents have identical t and xy. Heading is deliberately not an input.
        t=np.arange(30)
        xy=np.column_stack([t*2.,t*0.])
        z=signs(t,xy)[:,METHODS.index("M")]
        self.assertTrue(np.all(z[5:-5]==FORWARD))
        for heading in (0,np.pi):
            expected=np.sign(np.cos(heading))
            self.assertEqual(bool(np.all(z[5:-5]==expected)),heading==0)

    def test_rigid_mirror(self):
        rng=np.random.default_rng(871)
        t=np.repeat(np.arange(151),3)
        xy=rng.normal(0,.3,(len(t),2))
        xy[:,0]+=np.arange(len(t))%3*20
        xy[:,1]+=np.abs(t-71.5)*np.where(t<72,1.12,2.05)
        x2=xy[:,::-1]*[1,-1]+[400.,100.]
        a,b=infer(t,xy)
        c,d=infer(t,x2)
        np.testing.assert_equal(a,c)
        np.testing.assert_equal(b,d)

    def test_gap(self):
        ids=associate(np.array([0,4,9]),np.array([[1.,1.],[1.,1.],[1.,1.]]))
        np.testing.assert_equal(ids,[0,0,1])

    def test_association_is_one_to_one(self):
        t=np.repeat(np.arange(75),4)
        p=np.random.default_rng(911).normal(size=(len(t),2))
        k=associate(t,p)
        self.assertEqual(len(set(zip(t,k))),len(t))

    def test_bad_inputs(self):
        self.assertRaises(ValueError,associate,np.array([0,1]),np.array([[1,2],[np.inf,3]]))
        self.assertRaises(ValueError,associate,np.array([1,0]),np.array([[1,2],[3,4]]))
        self.assertEqual(len(associate(np.zeros(0,int),np.zeros((0,2)))),0)

    def test_nk_identical_observations(self):
        raw=Scene(np.random.default_rng(17).normal(size=(80,12,2)),10,{})
        a=observe(raw,12,"N",evaluation=True)
        b=observe(raw,12,"K",evaluation=True)
        c=observe(raw,12,"B",evaluation=True)
        self.assertEqual(fingerprint(*a),fingerprint(*b))
        self.assertNotEqual(fingerprint(*a),fingerprint(*c))
        self.assertEqual(fingerprint(a[0]),fingerprint(c[0]))
        self.assertEqual(len(observe(raw,12,"Q",evaluation=True)[0]),960)


class Evaluation(unittest.TestCase):
    def test_subsampled_heading(self):
        # 1 m/s motion along +x, body points toward -x. Positive annotated speed.
        x=np.zeros((51,1,4))
        x[:,0,0]=np.arange(len(x))*.04
        x[:,0,2]=np.pi
        x[:,0,3]=1.
        with patch("measure.load_scene",return_value=(x,2,{})):
            z,c,_=reference(1)
        self.assertEqual(c,1)
        self.assertEqual(z.shape,(11,3))
        self.assertEqual((z==-1).sum(),9)
        self.assertTrue(np.all(z[:,1:]==0))
        self.assertEqual(z[0,0],3)

    def test_minimum_width_gap(self):
        data=np.array([[-1,-1,-1,-1,0,-1,0,0,-1,-1,-1,-1]]).T
        e=true_events(data)
        self.assertEqual([len(x[1]) for x in e],[5])

    def test_id_swapped(self):
        data=np.full((10,2),REVERSE)
        ids=np.arange(10)%2
        t=np.arange(10)
        p=events(t,np.zeros_like(t),ids,np.ones(10,bool))
        a,i=match(true_events(data),p)
        self.assertEqual(len(a),1)
        self.assertAlmostEqual(i.max(),1/3)
        self.assertEqual(len(match(true_events(data),p,.5)[0]),0)

    def test_width_duplicates(self):
        t=np.arange(20)
        lab=np.full((20,1),-1)
        y=np.full((20,1),-1)
        r=measure(lab,1,t,np.zeros_like(t),t//10,y,("M",))["findings"]["M"]
        self.assertEqual((r["hit"],r["pred"],r["fp_class"]["fragment"]),(1,2,1))

    def test_hungarian_max_count(self):
        a=[(0,frozenset(range(20))),(22,frozenset(range(20,29)))]
        b=[(0,frozenset(range(6,29))),(0,frozenset(range(6)))]
        self.assertEqual(len(match(a,b)[0]),2)

    def test_no_partial_deletion(self):
        t=np.arange(6)
        r=measure(np.full((12,1),REVERSE),1,t,t*0,t*0,
                  np.full((6,1),UNSURE),("M",))["findings"]["M"]
        self.assertEqual((r["missed_observations"],r["withheld"]),(6,6))
        self.assertEqual((r["hit"],r["pred"]),(0,0))

    def test_zero_denominator(self):
        self.assertIsNone(metrics(0,0,35)["precision"])
        self.assertIsNone(metrics(0,0,0)["f1"])
        self.assertEqual(metrics(0,0,35)["f1"],0)
        self.assertEqual(quant([1.,2.,3.],.5),2)

    def test_units(self):
        self.assertFalse(set(DEV)&set(TEST))
        self.assertEqual(len(list(resamples(True))),729)
        for row in itertools.islice(resamples(),30):
            self.assertEqual(sum(i<=20 for i in row),6)
            self.assertEqual(sum(i>=22 for i in row),6)


if __name__=="__main__":
    unittest.main()
