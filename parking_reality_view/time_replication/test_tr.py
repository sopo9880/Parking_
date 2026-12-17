import unittest
import numpy as np
import config_tr as cfg
from phase import late, concatenate, confirm, phase_table, compare, decisions
from demo_tr import examples, straight, delay, scene
from witness import Candidate, clock
from score_tr import geometry
from summary_tr import problem, outcome, success
from audit_tr import tables, score, challenge, error


class Sensor(unittest.TestCase):
    def test_extent(self):
        for n in (0,3,-3,6,-6):
            t,p=late(np.arange(400),np.arange(400),n)
            self.assertTrue(np.array_equal(t,np.arange(388)))
            self.assertTrue(np.array_equal(t+6-n,p))

    def test_independent_windows(self):
        x=straight(range(42,73))
        z=concatenate(x,x)
        self.assertEqual(len(z),62)
        self.assertEqual(z[-1,0],542)
        self.assertTrue(np.all(z[31:,5]!=x[:,5]))

    def test_duplicate_ticks(self):
        t=np.repeat(np.arange(400),2)
        a,b=late(t,t,5)
        self.assertEqual(len(a),776)
        self.assertTrue(np.array_equal(a+1,b))

    def test_empty_first(self):
        x=straight(range(42,73))
        self.assertEqual(concatenate(x[:0],x)[0,0],512)

    def test_plan(self):
        self.assertEqual(len(set(cfg.EDGES)),13)
        self.assertEqual([cfg.KIND.count(g)*24 for g in cfg.GROUPS],[48,24,48,96,96])
        self.assertFalse(set(cfg.SPLIT['test'])&set(sum(cfg.OLD.values(),())))

    def test_two_clock_intervals(self):
        for _,_,swap,step in cfg.EDGES[3:]:
            self.assertGreater(abs(step+940*swap),2)


class Temporal(unittest.TestCase):
    def setUp(self):
        self.c=Candidate(np.eye(3),36,30.,0.)
        self.x=straight(range(40,120))

    def test_all_lags(self):
        for q in range(-10,11):
            r=confirm(self.c,self.x,delay(self.x,q),q)
            self.assertTrue(r.clear)
            self.assertEqual((r.phase,r.hits,r.span),(q,80,79))

    def test_one_tick_tolerance(self):
        for q in (-1,1):
            r=confirm(self.c,self.x,delay(self.x,q),0)
            self.assertTrue(r.clear)
            self.assertEqual(r.phase,q)

    def test_jump_direction(self):
        for q in (-10,0,10):
            for step in (-6,-3,3,6):
                r=confirm(self.c,self.x,delay(self.x,q+step),q)
                self.assertFalse(r.clear)
                self.assertGreater(r.rival,r.mass)

    def test_guard_band(self):
        p=straight(range(388))
        for q in (-16,16):
            x=delay(p,q)
            _,table=phase_table(self.c,p,x[(x[:,0]>=0)&(x[:,0]<388)])
            self.assertTrue(np.all(table[q]==1000))

    def test_opposite_motion(self):
        b=self.x.copy()
        b[:,3]*=-1
        r=confirm(self.c,self.x,b,0)
        self.assertFalse(r.clear)
        self.assertEqual(r.hits,0)

    def test_duplicate_match(self):
        a=np.repeat(self.x,2,axis=0)
        self.assertEqual(confirm(self.c,a,a,0),confirm(self.c,self.x,self.x,0))

    def test_no_pose(self):
        self.assertFalse(confirm(None,self.x,self.x,0).clear)

    def test_no_data(self):
        r=confirm(self.c,self.x,self.x[:0],0)
        self.assertEqual((r.mass,r.rival,r.remote,r.clear),(0,0,355,False))

    def test_damped(self):
        p=straight(range(16,41))
        mass,_=phase_table(self.c,p,p)
        self.assertEqual(mass[0],6000*25000//31000)

    def test_distant_challenge(self):
        data=examples()['echo']
        self.assertGreaterEqual(data['peaks'],8)
        self.assertEqual(data['verdicts'],[1,1,1,0])

    def test_low_count_challenge(self):
        data=examples()['sparse']
        self.assertEqual(data['votes'],10)
        self.assertEqual(data['verdicts'],[1,1,0,1])

    def test_silence(self):
        self.assertEqual(examples()['silent']['verdicts'],[1,1,0,0])

    def test_pool_dominated(self):
        d=examples()['jump']
        self.assertEqual((d['first'],d['second'],d['pooled']),(2,8,2))
        self.assertEqual(d['verdicts'],[1,1,0,0])

    def test_steady(self):
        self.assertEqual(examples()['steady']['verdicts'],[1,1,1,1])

    def test_changing_permutation(self):
        a=self.x.copy()[::-1]
        self.assertEqual(confirm(self.c,a,self.x,0),confirm(self.c,self.x,self.x,0))

    def test_empty_early_not_fixed(self):
        w,p,h,r=compare(self.c,self.x[:0],self.x,self.x,self.x)
        self.assertEqual(decisions(w,p,h,r),(False,True,False,False))


class Audit(unittest.TestCase):
    def test_independent_toys(self):
        for mode in ['steady','jump','echo','silent','sparse']:
            c,a,b,x,y=scene(mode)
            w,p,h,r=compare(c,a,b,x,y)
            first,_=tables(c.matrix,a,b)
            second,control=tables(c.matrix,x,y,True)
            for z,manual in zip([w,p,h],[score(first),score(first,second),score(second)]):
                self.assertEqual((z.lag,z.hits,z.span,z.ok),(*manual[:3],manual[-1]))
            self.assertEqual(challenge(control,w.lag),list(r.__dict__.values()))

    def test_random_phase(self):
        rng=np.random.default_rng(178)
        for _ in range(12):
            c,a,b,x,y=scene('steady')
            y[:,1:3]+=rng.normal(0,.5,y[:,1:3].shape)
            y[:,0]=rng.integers(0,388,size=len(y))
            for q in (-9,4,10):
                _,phases=tables(c.matrix,x,y,True)
                self.assertEqual(challenge(phases,q),list(confirm(c,x,y,q).__dict__.values()))

    def test_metric(self):
        d={k:np.eye(3) for k in ('P0','H0','B0','B1','L0','L1')}
        d['R0']=np.array([0.,10.,0.,30.])
        d['R1']=np.array([2.,22.,0.,20.])
        for v in [0.,.999,1.25,1.251]:
            d['H0'][0,2]=d['P0'][0,2]=v
            self.assertAlmostEqual(geometry(d,0,0,1),v)
            self.assertEqual(error(d,0,1,0)[0],round(1000*v))

    def test_no_accepted_negative(self):
        r=dict(geo=1,ref=0,first=[0],pool=[0],take=[1,1,1,1])
        for m in cfg.MODES:
            self.assertEqual(success(m,'near',r),1)
            for g in cfg.GROUPS[1:]:
                self.assertEqual(success(m,g,r),0)

    def test_keeps_first_lag(self):
        z=dict(geo=1,ref=0,first=[2],pool=[0],take=[1,1,1,1])
        self.assertEqual([success(m,'near',z) for m in cfg.MODES],[0,1,0,0])

    def test_truth_not_supplied(self):
        from inspect import signature
        self.assertEqual(list(signature(compare).parameters),['c','first_a','first_b','second_a','second_b'])

    def test_known_failures_not_waived(self):
        self.assertFalse(outcome({'regression':dict(blocked=1,known=2)},{'gates':{}})['regression'])

    def test_first_failure(self):
        self.assertEqual(problem({'geo':0}),'geometry')
        self.assertEqual(problem({'geo':1,'first':[0]}),'first')
        self.assertEqual(problem({'geo':1,'first':[1],'confirm':[0,9,20,4010,0,8,0]}),'remote')


if __name__=='__main__':
    unittest.main()
