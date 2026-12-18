import unittest
from blind import *
class Boundaries(unittest.TestCase):
 def test_zero(self):self.assertTrue(np.array_equal(normal([0,0]),[0,0]))
 def test_cos(self):
    a=dist([[1,0],[1,0],[0,1]]);self.assertEqual(a[0,1],0);self.assertEqual(a[1,2],1)
 def test_cross_only(self):
    m=np.array([[0,.1,.4],[.1,0,.5],[.4,.5,0]]);self.assertAlmostEqual(threshold(m,[0,0,1]),.36)
 def test_no_domain(self):
    with self.assertRaises(ValueError):threshold(np.zeros((3,3)),[1,1,1])
 def test_chain(self):
    x=np.abs(np.arange(5)[:,None]-np.arange(5)[None,:]);self.assertEqual(groups(x,1),[0]*5);self.assertTrue(all(k<0 for k in groups(x,1,True)))
 def test_two(self):self.assertEqual(groups(np.zeros((2,2)),0),[-1,-1])
 def test_three(self):self.assertEqual(groups(np.zeros((3,3)),0,True),[0]*3)
 def test_sparse_metric(self):
    z=metrics([0,0,0,-1],[1,1,1,0]);self.assertEqual((z['tp'],z['rare_tp'],z['fp'],z['assigned']),(3,3,0,3))
 def test_mixed(self):self.assertEqual(metrics([0]*3,[1,2,3])['fp'],3)
 def test_abstain(self):self.assertEqual(metrics([-1]*3,[0]*3)['tp'],0)
 def test_consistency(self):
    r=np.random.default_rng(3)
    for _ in range(20):
       v=dist(r.normal(size=(12,9)));y=groups(v,.85,True)
       for i,j in itertools.combinations(range(12),2):
          if y[i]>=0 and y[i]==y[j]:self.assertLessEqual(v[i,j],.85)

