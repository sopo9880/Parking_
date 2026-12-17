import unittest
import numpy as np
from rows import rows, support, periodic, filter_columns, complete, propose, orientation
from measure_rc import score, lanes, nearest, back
from decision_rc import percentile, paired, pool
from settings import METHODS
from scene_lm import project


def line(y=0,shift=0,p=2.5):
    return np.array([[shift+x*p,y] for x in (0,1,2,4,5,8,10,11)],float)


def demo(size=1):
    C=np.concatenate([line(j*6.5) for j in range(4)])
    return C[:,None]+size*np.array([[-1,-2.35],[-1,2.35],[1,2.35],[1,-2.35]])


class Rows(unittest.TestCase):
    def test_direct(self):
        q=demo()
        self.assertTrue(np.array_equal(propose(q)['O'],q.mean(1)))

    def test_empty(self):
        out=propose(np.empty((0,4,2)))
        self.assertTrue(all(x.shape==(0,2) for x in out.values()))

    def test_few(self):
        self.assertTrue(all(len(v)==0 for k,v in propose(demo()[:5]).items() if k!='O'))

    def test_collinear(self):
        self.assertEqual(len(propose(np.vstack([demo()[:8],demo()[:8]]))['R']),0)

    def test_nan(self):
        q=demo()
        q[0,0,1]=np.nan
        self.assertRaises(ValueError,propose,q)

    def test_rows(self):
        self.assertEqual(sorted(map(len,rows(demo().mean(1)))),[8]*4)

    def test_minimum(self):
        self.assertEqual(rows(line()[:2]),[])

    def test_pitch(self):
        self.assertAlmostEqual(periodic([line(p=2.7)])[0],2.7)

    def test_middle(self):
        self.assertEqual(len(complete([line()],'M')),2)

    def test_integer(self):
        self.assertEqual(len(complete([line()],'F')),4)

    def test_occult(self):
        points=propose(demo())['R']
        self.assertEqual(len(points),16)
        self.assertAlmostEqual(float(np.min(np.linalg.norm(points-[7.5,0],axis=1))),0,places=6)

    def test_gap_too_long(self):
        p=np.array([[0.,0.],[25.,0.],[27.5,0.]])
        self.assertEqual(complete([p],'F'),[])

    def test_tilt(self):
        H=np.array([[9,.3,120],[.4,-7,500],[.002,.003,1]])
        points=project(H,demo())
        found=back(propose(points)['R'],H)
        self.assertEqual(len(found),16)
        self.assertLess(np.min(np.linalg.norm(found-[7.5,0],axis=1)),1e-4)

    def test_biased(self):
        self.assertEqual(len(propose(demo(1.2))['R']),16)

    def test_column(self):
        self.assertEqual(len(propose(demo())['V']),0)

    def test_witness(self):
        sample=[(np.array([7.5,0]),0,2.5)]
        groups=[line(j*6.5) for j in range(4)]
        groups[2]=line(13,2.5)
        self.assertEqual(len(filter_columns(sample,groups)),1)

    def test_boundary_ignorance(self):
        # Two indistinguishable lots: one contains a stall; the other contains a crosswalk.
        z=propose(demo())
        self.assertGreater(len(z['R']),0)
        self.assertTrue(np.array_equal(z['R'],propose(demo())['R']))

    def test_reverse_order(self):
        q=demo()
        a,b=[propose(x)['R'] for x in (q,q[::-1])]
        self.assertTrue(np.allclose(a,b))


class Scoring(unittest.TestCase):
    def setUp(self):
        truth=np.array([[0.,0.],[3.,0.],[6.,0.]])
        self.ref=truth,np.tile([3.,5.],(3,1)),np.array([[[10.,-2.],[10.,2.]]])
        self.f={'camera':np.eye(3),'world':np.array([[0.,0.],[6.,0.]]),'base_O':np.array([[0.,0.]])}
        for m in METHODS:
            self.f['base_'+m]=np.array([[0.,0.],[3.,0.],[3.,0.],[10.,0.],[7.3,0.]])
        self.r=score(self.f,self.ref,'base')

    def test_known(self):
        self.assertEqual(self.r['scope']['missing'],2)
        self.assertEqual(self.r['scope']['natural'],1)
        self.assertEqual(self.r['methods']['R']['natural'],1)

    def test_borders(self):
        self.assertEqual(self.r['methods']['R']['edge'],1)

    def test_double(self):
        m=self.r['methods']['R']
        self.assertEqual([m[k] for k in ('hit','repeat','seen','whole')],[1,1,1,2])

    def test_lane(self):
        self.assertEqual(self.r['methods']['R']['lane'],1)
        self.assertTrue(np.array_equal(lanes(np.array([[11.5,0],[11.,4.]]),self.ref[2]),[True,False]))

    def test_degenerate(self):
        self.assertTrue(lanes(np.array([[1.,0.]]),np.zeros((1,2,2)))[0])

    def test_totals(self):
        self.assertAlmostEqual(pool([self.r,self.r])['methods']['R']['f1'],2/7)

    def test_equal(self):
        out=paired([pool([self.r])]*6)
        self.assertEqual(out['draws'],729)
        self.assertEqual(out['interval'],[0,0])

    def test_quantile(self):
        self.assertAlmostEqual(percentile([4,3,1,2],.25),1.75)

    def test_no_oracle(self):
        self.f['base_V']=np.empty((0,2))
        cell=pool([score(self.f,self.ref,'base')])['methods']['V']
        self.assertEqual(cell['f1'],0)
        self.assertIsNone(cell['precision'])


if __name__=='__main__':
    unittest.main()
