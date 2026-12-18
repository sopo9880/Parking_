import unittest
from vectors import *
class Test(unittest.TestCase):
 def test_shapes(self):
  a,b=small(Image.new('RGB',(33,18)));self.assertEqual((a.size,b.size),((8,6),(32,24)))
 def test_constant(self):
  a,b=small(Image.new('RGB',(100,80),(88,23,42)));self.assertTrue(np.all(np.asarray(b)==[88,23,42]))
 def test_mono(self):
  p=small(Image.new('RGB',(40,30),'red'));x=view(p,'G');self.assertTrue(np.array_equal(x[:,:,0],x[:,:,2]))
 def test_colour(self):self.assertEqual(view(small(Image.new('RGB',(20,30),'red')),'C').shape,(224,224,3))
 def test_unit(self):self.assertTrue(np.allclose(unit(np.array([[3.,4.],[7.,0.]])),[[.6,.8],[1,0]]))
 def test_tie(self):
  u=unit(np.array([[1.,1.],[1,0],[0,1]]));self.assertEqual(ranking('C',u,0,[1,2],['a','z','b']),[2,1])
 def test_mean(self):
  u=np.array([[0.],[3],[4]]);self.assertEqual(ranking('A',u,0,[2,1],['b','z','a']),[1,2])
 def test_dot_l2(self):
  u=unit(np.random.default_rng(6).normal(size=(12,8)));idx=list(range(1,12));self.assertEqual(ranking('C',u,0,idx,list(map(str,range(12)))),sorted(idx,key=lambda i:np.sum((u[0]-u[i])**2)))
 def test_unknown_arm(self):
  with self.assertRaises(KeyError):view(small(Image.new('RGB',(20,30))),'X')
