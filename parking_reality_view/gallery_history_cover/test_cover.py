import unittest
from cover import *
class History(unittest.TestCase):
 def test_history_length(self):
    with self.assertRaises(ValueError):selection(np.eye(4))
 def test_duplicates(self):self.assertEqual(selection(np.array([[1.,0]]*12))['K'],(0,1,2))
 def test_controls(self):
    x=selection(np.eye(12));self.assertEqual(x['U'],(0,5,11));self.assertEqual(len(x['A']),12)
 def test_three_states(self):
    x=np.repeat(np.eye(3),4,axis=0);z=selection(x)['K'];self.assertEqual({i//4 for i in z},{0,1,2})
 def test_no_lookup(self):self.assertEqual(classify([[[1.,0]],[[0,1.]]],[.5,.5],.2),-1)
 def test_known(self):self.assertEqual(classify([[[1.,0]],[[0,1.]]],[0,1.],.2),1)
 def test_tie(self):self.assertEqual(classify([[[1.,0]],[[1.,0]]],[1.,0],.2),-1)
 def test_normal(self):self.assertTrue(np.array_equal(distances(np.eye(2),np.eye(2)),[[0,1],[1,0]]))
 def test_unknown(self):self.assertEqual(counts([1,-1],[-1,-1])['bad'],1)
 def test_wrong(self):self.assertEqual(counts([0,1,-1],[0,0,0])['wrong'],1)
 def test_cover_no_worse(self):
    r=np.random.default_rng(22);v=r.normal(size=(12,6));v/=np.linalg.norm(v,axis=1)[:,None];z=selection(v);d=distances(v,v)
    self.assertLessEqual(d[:,z['K']].min(1).max(),d[:,z['U']].min(1).max()+1e-12)

