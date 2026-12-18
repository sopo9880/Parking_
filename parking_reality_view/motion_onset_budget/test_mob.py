import unittest
import numpy as np
from mob import *
class Onset(unittest.TestCase):
 def test_mass(self):
    z=raster([[1,2],[5,-1],[np.nan,np.nan]]);self.assertAlmostEqual(sum(z.values()),2)
 def test_order(self):
    a=np.array([[3,2],[-1,7],[1,0]]);self.assertEqual(raster(a),raster(a[::-1]))
 def test_constant(self):self.assertFalse(cue(np.zeros((20,2,2))).any())
 def test_no_future(self):
    a=np.random.default_rng(8).normal(size=(22,5,2));np.testing.assert_array_equal(cue(a[:13]),cue(a)[:13])
 def test_rr_recovered(self):
    z=np.zeros((42,3,2))
    for s in (2,4):
       for ph in range(s):
          for start in range(3):
             self.assertEqual(schedule(z,s,ph,start,'R'),schedule(z,s,ph,start,'J'))
 def test_budget_starve(self):
    z=np.zeros((180,3,2));z[:,0,:]=99
    for a in 'RCJ':
       v=schedule(z,2,0,0,a);self.assertEqual(len(v),90);self.assertEqual(set(v),{0,1,2});self.assertLessEqual(max(max(np.diff([j for j,x in enumerate(v)if x==k]))for k in range(3)),5)
 def test_no_future_schedule(self):
    z=np.random.default_rng(9).normal(size=(100,3,2));self.assertEqual(schedule(z,2,1,2,'J')[:16],schedule(z[:33],2,1,2,'J'))
 def test_true_onset(self):
    a=np.zeros((60,1,2));a[28:,0,0]=np.arange(32)*.36;e=events(a);self.assertEqual(len(e),1);self.assertEqual(e,independent_events(a));self.assertGreaterEqual(e[0][0],30)
 def test_bad_future(self):
    a=np.zeros((60,1,2));a[30,0,0]=.85;self.assertEqual(events(a),[])
 def test_gap_no_anchor(self):
    a=np.zeros((50,1,2));a[20:23]=np.nan;a[23:,0,0]=12;self.assertFalse(events(a))
 def test_sparse_deadline(self):
    z=[0,1,2]*4;d=summarize(z,[[(6,0),(7,3)],[],[]],24,2,0);self.assertEqual(d[0]['hist'][0],1);self.assertEqual(d[0]['hist'][5],1)

