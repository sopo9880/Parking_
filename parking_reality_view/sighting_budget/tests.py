import unittest
from budget import *
class T(unittest.TestCase):
 def test_disjoint(self):self.assertFalse(overlaps((0,0,5,5),(5,5,5,5)))
 def test_match(self):self.assertTrue(overlaps((0,0,5,5),(0,0,5,5)))
 def test_new(self):self.assertEqual(novel([],[(1,1,5,5)]),1)
 def test_gone(self):self.assertEqual(novel([(1,1,5,5)],[]),0)
 def test_no_double(self):self.assertEqual(novel([(0,0,10,10)],[(0,0,10,10),(1,1,10,10)]),1)
 def test_augment(self):self.assertEqual(novel([(2,0,10,10),(8,0,10,10)],[(5,0,10,10),(0,0,4,10)]),0)
 def test_rotation(self):self.assertEqual(schedule([2,3,4],{},lambda c,t:[],'Q',0,8),[2,3,4,2,3,4,2,3])
 def test_fair(self):
  ts={(c,k,n):(100 if c==1 else 0,100 if c==1 else 0) for c in [1,2,3] for k in range(1,7) for n in range(3)};q=schedule([1,2,3],ts,lambda c,t:[],'A',0,25)
  for c in (1,2,3):z=[j for j,a in enumerate(q) if a==c];self.assertLessEqual(max(y-x for x,y in zip(z,z[1:])),6)
 def test_training(self):self.assertEqual(learn({})[1,1,0],(0.,0.))
if __name__=='__main__':unittest.main()
