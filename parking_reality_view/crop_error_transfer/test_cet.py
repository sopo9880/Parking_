import unittest
from visual import desc,train,predict,np
from cet_stats import rank_evidence
class Audit(unittest.TestCase):
 def test_feature(self):self.assertEqual(len(desc(np.zeros((40,50,3),np.uint8),[1,1,12,14])),168)
 def test_edge(self):self.assertTrue(np.all(np.isfinite(desc(np.ones((40,50,3),np.uint8),[0.,0.,1.,1.]))))
 def test_constant(self):
    X=[[3,5]]*10;m=train(X,[0,1]*5);np.testing.assert_allclose(predict(m,X),0,atol=1e-6)
 def test_direction(self):
    m=train([[0],[1],[2],[3]],[0,0,1,1]);a=predict(m,[[.5],[2.5]]);self.assertLess(a[0],a[1])
 def test_allties(self):
    r=rank_evidence([1,1,1,1],[1,0,0,1]);self.assertEqual(r['ap'],.5);self.assertEqual(r['hits'],1)
 def test_perfect(self):self.assertEqual(rank_evidence([3,2,1],[1,1,0])['ap'],1)
 def test_last(self):self.assertEqual(rank_evidence([1,2,3],[1,0,0])['ap'],1/3)
 def test_empty_errors(self):self.assertIsNone(rank_evidence([1],[0])['ap'])
