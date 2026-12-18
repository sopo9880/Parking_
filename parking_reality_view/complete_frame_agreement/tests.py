import unittest
from core import *
class Tests(unittest.TestCase):
 def test_permuted(self):
  a=[[0,0,1,1],[2,2,3,3]];self.assertEqual(hits(iou(a,a[::-1]),.5),2)
 def test_distinct(self):
  self.assertEqual(hits(np.array([[1.,.6],[.7,.1]]),.5),2)
 def test_zero(self):self.assertEqual(hits(iou([],[]),.5),0)
 def test_degenerate(self):self.assertEqual(iou([[0,0,0,0]],[[0,0,0,0]])[0,0],0)
 def test_filter(self):self.assertEqual(probe(dict(Y=[],V=[],H=[]))['F'],0)
 def test_full(self):
  a=[[0,0,5,5]];self.assertEqual(probe(dict(Y=a,V=a,H=a))['F'],1)
 def test_equal_not_same(self):
  a=[[0,0,5,5]];x=probe(dict(Y=a,V=a,H=[[10,10,15,15]]));self.assertEqual((x['C'],x['F']),(1,0))
 def test_enum(self):
  for i in range(512):
   m=np.array([(i>>j)&1 for j in range(9)]).reshape(3,3)
   self.assertEqual(hits(m,.5),augment(m,.5))
 def test_quota(self):
  rows=[dict(group='a',n=i%2,strength=[i,1,0],pixel=str(i)) for i in range(8)];select(rows)
  self.assertEqual([sum(r[k] for r in rows)for k in 'GBR'],[2,2,2]);self.assertEqual([r['pixel']for r in rows if r['G']],['6','7'])
