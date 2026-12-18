import unittest
from full import *
class T(unittest.TestCase):
 def calc(self,pairs,ms,n=3):
  boxes=[np.array([0,0,8,8])for i in range(n)]
  return maps((8,8),boxes,lambda i,x,y:np.full(len(x),ms[i],bool),lambda i,j,x,y:np.full(len(x),pairs.get((i,j),2),np.uint8))
 def test_region(self):self.assertEqual(region([.5,.5,4.5,4.5],np.array([0,4]),np.array([0,4])),(0,0,1,1))
 def test_inter(self):self.assertFalse(okay(intersect((0,0,2,2),(2,0,3,2))))
 def test_single(self):
  x,y,n,m,w=self.calc({},[True],1);self.assertTrue((m==1).all()and (w==1).all())
 def test_no(self):
  x,y,n,m,w=self.calc({},[],0);self.assertEqual(int(w.sum()+m.sum()),0)
 def test_duel_win(self):
  x,y,n,m,w=self.calc({(0,1):1},[True,True],2);self.assertTrue((m==0).all()and (w==2).all())
 def test_three(self):
  x,y,n,m,w=self.calc({(0,1):0,(0,2):0,(1,2):2},[False,True,True]);self.assertTrue((w==1).all())
 def test_cycle(self):
  x,y,n,m,w=self.calc({(0,1):0,(0,2):1,(1,2):0},[False,False,True]);self.assertTrue((w==0).all()and (m==3).all())
 def test_neither(self):
  x,y,n,m,w=self.calc({},[True,False],2);self.assertTrue((w==0).all()and(m==1).all())
 def test_stride(self):
  xs,ys,n,m,w=maps((9,13),[],None,None);self.assertEqual(n.shape,(3,4));self.assertEqual(xs[-1],12)

