import unittest
from size import *
class Tests(unittest.TestCase):
 def test_rank_ties(self):self.assertEqual(quant(np.array([1.,2]),np.array([[1,0],[1,2],[4,4]])).tolist(),[1/3,.5])
 def test_monotone(self):
  ref=np.stack([np.linspace(0,1,40),np.linspace(0,1,40),np.arange(40),np.arange(40)*.5],axis=1);z=ref[19];new=ref.copy();new[:,2:]=new[:,2:]*2+3
  self.assertTrue(np.array_equal(describe(z,ref)[2:],describe(new[19],new)[2:]))
 def test_empty(self):self.assertTrue(all(not v for v in sort_options(np.zeros(6),[]).values()))
 def test_recent(self):
  x=np.zeros(6);a=sort_options(x,[(4,6,x),(1,3,x),(3,3,x)]);self.assertEqual(a['T'],[1,3,4])
 def test_feature(self):
  x=np.zeros(6);a=sort_options(x,[(3,9,x),(5,1,x+8)]);self.assertEqual(a['S'],[3,5]);self.assertEqual(a['T'],[5,3])
 def test_fragment(self):
  z=np.array([[1,4,t,100,100,20,40]for t in (1,5,13,60,72)]);rec,g,b=fragments(z);self.assertEqual((len(rec),len(set(g.values())),b),(2,1,0))
 def test_conflicts(self):
  z=np.array([[1,4,t,x,100,20,40]for t,x in ((1,1),(5,1),(5,4),(13,1))]);self.assertEqual(fragments(z)[2],1)
 def test_duplicate(self):
  z=np.array([[1,4,t,100,100,20,40]for t in (1,5,5,13)]);self.assertEqual(len(fragments(z)[0]),1)
 def test_short(self):
  z=np.array([[1,4,t,100,100,20,40]for t in (1,5)]);self.assertEqual(len(fragments(z)[0]),0)
