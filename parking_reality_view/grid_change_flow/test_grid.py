import random,unittest,numpy as np
from grid_flow import *
class Test(unittest.TestCase):
 def test_transfer(self):
    o,k=methods([(1,1)],[(2.1,1)],(0,0,8,8));self.assertEqual(o['F'],(1,1));self.assertEqual(o['J'],(0,0));self.assertEqual(k,1)
 def test_distant(self):
    o,k=methods([(1,1)],[(6,6)],(0,0,8,8));self.assertEqual(o['J'],(1,1));self.assertEqual(k,0)
 def test_dir(self):self.assertEqual(methods([],[(1,1)],(0,0,8,8))[0]['G'],(1,0))
 def test_inside(self):self.assertEqual(bins([(0,0),(8,8),(8,0),(7.99,7.99)],(0,0,8,8),8).sum(),2)
 def test_capacity(self):
    n=np.array([5,0,0,0]);m=np.array([0,3,4,0]);self.assertEqual(flow(n,m,2),5);self.assertEqual(match_units(n,m,2),5)
 def test_ambiguity(self):
    a,af=methods([(1,1)],[(1,1)],(0,0,8,8));self.assertEqual(a['F'],(0,0)) # same appearance whether replaced or stayed
 def test_random(self):
    r=random.Random(608)
    for _ in range(200):
       a,b=([[r.randrange(8),r.randrange(8)] for _ in range(r.randrange(20))] for j in range(2));methods(a,b,(0,0,8,8))
if __name__=='__main__':unittest.main()

