import unittest
from cycle import *
def example():
 p={1:['a','d'],2:['b','e'],3:['c','f']};top={}
 for src,b,c in [('a','b','c'),('d','e','f')]:top.update({(src,2):b,(src,3):c,(b,1):src,(b,3):c,(c,1):src,(c,2):b})
 return p,top,{k:(.9 if k[0] in 'def' else .4)for k in top}
class Test(unittest.TestCase):
 def test_triangle(self):
  z=decisions(*example(),1,2,3);self.assertTrue(all(r[3]['U']for r in z))
 def test_not_mutual(self):
  p,t,m=example();t['b',1]='d';z=decisions(p,t,m,1,2,3);self.assertFalse(z[0][3]['M']);self.assertFalse(z[0][3]['U'])
 def test_return(self):
  p,t,m=example();t['c',1]='d';z=decisions(p,t,m,1,2,3);self.assertTrue(z[0][3]['T']);self.assertFalse(z[0][3]['U'])
 def test_disagreement(self):
  p,t,m=example();t['b',3]='f';z=decisions(p,t,m,1,2,3);self.assertFalse(z[0][3]['T'])
 def test_budget(self):
  p,t,m=example();t['f',1]='a';z=decisions(p,t,m,1,2,3);self.assertEqual(sum(r[3]['P']for r in z),sum(r[3]['U']for r in z));self.assertTrue(z[1][3]['P']);self.assertFalse(z[1][3]['U'])
 def test_absent(self):
  p,t,m=example();p[1]=[];self.assertEqual(decisions(p,t,m,1,2,3),[])
 def test_reverse(self):
  p,t,m=example();z=decisions(p,t,m,1,2,3);w=decisions(p,t,m,2,1,3);self.assertEqual({(a,b,c)for a,b,c,d,s in z},{(b,a,c)for a,b,c,d,s in w})
 def test_label_free(self):
  p,t,m=example();z=decisions(p,t,m,1,2,3);self.assertEqual(z,decisions(p,dict(reversed(list(t.items()))),m,1,2,3))
