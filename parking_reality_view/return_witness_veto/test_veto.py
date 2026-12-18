import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'viewport_exit_evidence'))
from veto import *
class Witness(unittest.TestCase):
 def test_empty(self):self.assertIsNone(nearest(np.zeros(2),np.empty((0,2))))
 def test_same_distance_ambiguous(self):self.assertIsNone(nearest(np.zeros(2),np.array([[-.01,0],[.01,0]])))
 def test_distant(self):self.assertIsNone(nearest(np.zeros(2),np.array([[.019,0]])))
 def test_foreground_birth(self):self.assertEqual(born(np.array([[.1,.1]]),np.array([[.11,.11],[.8,.8]])).tolist(),[False,True])
 def test_no_prior(self):self.assertTrue(born(np.empty((0,2)),np.array([[.1,.8]])).all())
 def test_reappearance(self):
    x=np.full((12,2,2),np.nan);x[:4,0]=(.4,.6);x[8:,0]=(.401,.603);r=witnesses(x,3,0);self.assertEqual(r['A'],(8,0));self.assertEqual(r['F'],(8,0))
 def test_distractor(self):
    x=np.full((12,2,2),np.nan);x[:4,0]=(.4,.6);x[:,1]=(.41,.6);r=witnesses(x,3,0);self.assertIn('A',r);self.assertNotIn('F',r)
 def test_end(self):self.assertIsNone(witnesses(np.zeros((7,1,2)),3,0))
 def test_permutation(self):
    x=np.array([[.4,.2],[np.nan,np.nan],[.2,.4],[.3,.7]]);v,i=points(x);p=np.array([2,1,3,0]);w,j=points(x[p]);self.assertTrue(np.array_equal(v,w));self.assertEqual(i.tolist(),p[j].tolist())
 def test_long_no_extra(self):
    x=np.zeros((200,9,2))+.01;v=observed(x,550,'short');w=observed(x,550,'long');b=np.isfinite(w);self.assertTrue(np.isfinite(v)[b].all());self.assertTrue((v[b]==w[b]).all())
 def test_pre_effect(self):
    x=np.full((20,1,2),np.nan);x[:10,0]=(.2,.5);r=witnesses(x,9,0);self.assertIn('H',r);self.assertNotIn('A',r);self.assertNotIn('F',r)

