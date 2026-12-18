import unittest
from route import *
class Test(unittest.TestCase):
 def test_tie(self):self.assertEqual(choose([[],[],[]],[(1,1)]*3,2),dict(R=2,D=2,S=2))
 def test_empty(self):self.assertEqual(choose([[[0,0,1,2]],[],[]],[(20,20)]*3,1)['S'],0)
 def test_scale(self):self.assertEqual(choose([[[0,0,1,1]],[[0,0,2,2]],[]],[(2,2),(8,8),(1,1)],0)['S'],1)
 def test_dense(self):self.assertEqual(choose([[],[[0,0,1,1]],[]],[(1,1)]*3,0)['D'],1)
 def test_groups(self):self.assertEqual(len(bundles()),64)
 def test_oracle(self):self.assertEqual(select('Q',0,{},[1,1,1],[2,2,2],[1,2,1]),[1])
 def test_nooracle(self):self.assertEqual(select('S',0,{'S':2},None,None,None),[2])
if __name__=='__main__':unittest.main()
