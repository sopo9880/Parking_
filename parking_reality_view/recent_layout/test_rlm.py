import unittest,numpy as np
from layout_gate import choose,similarity
from rlm_stats import f,pr
class Test(unittest.TestCase):
 def test_threshold(self):
    self.assertEqual(choose(.6,0),'O');self.assertEqual(choose(.59,.65),'R');self.assertEqual(choose(.599,.649),'U')
 def test_one_to_one(self):
    self.assertEqual(similarity([[0,0],[.3,.3]],[[0,0]]),(2/3,1))
 def test_inclusive(self):
    self.assertEqual(similarity([[0,0]],[[3,0]]),(1.,1));self.assertEqual(similarity([[0,0]],[[3.001,0]]),(0.,0))
 def test_missing(self):self.assertEqual(similarity([],[[0,0]]),(0.,0))
 def test_asym(self):self.assertEqual(similarity([[3,4]],[[2,3],[40,1]]),similarity([[2,3],[40,1]],[[3,4]]))
 def test_unknown(self):self.assertIsNone(pr(dict(said=0,empty=0)));self.assertEqual(f(dict(tp=0,truth=5,pred=0)),0.)
if __name__=='__main__':unittest.main()

