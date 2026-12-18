import unittest,itertools
from graph import *
def classify(edges):
 g=np.array([[{int(a),int(b)} in edges for a,b in zip(I,J)]]);return {k:bool(v[0]) for k,v in batch(g).items()}
class TestGraph(unittest.TestCase):
 def test_empty(self):self.assertFalse(any(classify([]).values()))
 def test_star(self):self.assertEqual(classify([{0,2},{0,4},{0,5}]),dict(P=True,N=True,D=False,C=False))
 def test_triangle(self):self.assertEqual(classify([{0,2},{0,4},{2,4}]),dict(P=True,N=True,D=False,C=True))
 def test_disjoint(self):self.assertTrue(all(classify([{1,2},{3,4}]).values()))
 def test_single(self):self.assertEqual(classify([{1,2}]),dict(P=True,N=False,D=False,C=False))
 def test_brute(self):
    x=np.random.default_rng(300).normal(0,.07,(70,11,2));r=batch(graph(x));self.assertTrue(all(r[k][i]==v for i,row in enumerate(x) for k,v in exact(row).items()))
 def test_one_corrupt(self):
    rng=np.random.default_rng(3);x=np.array([np.c_[np.arange(11)*.009,np.zeros(11)]+disk(11,rng) for _ in range(121)]);s,t=corrupted(x,rng);self.assertFalse(batch(graph(s))['C'].any());self.assertGreater(batch(graph(s))['N'].sum(),110)
if __name__=='__main__':unittest.main()

