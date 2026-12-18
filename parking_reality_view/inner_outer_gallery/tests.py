import unittest
from core import *
from audit import group,rebuild
class T(unittest.TestCase):
 def setUp(self):self.a=np.mod(np.arange(32*48*3).reshape(32,48,3),123).astype('uint8')
 def test_full(self):m,_=variants(self.a);np.testing.assert_array_equal(self.a,m[0])
 def test_equal(self):
  m,_=variants(self.a);self.assertEqual(768,int(np.all(m[1]==[124,116,104],axis=2).sum()));self.assertEqual(768,int(np.all(m[2]==[124,116,104],axis=2).sum()))
 def test_inner(self):
  m,_=variants(self.a);x=self.a.copy();x[:4]=255;np.testing.assert_array_equal(variants(x)[0][1],m[1])
 def test_outer(self):
  m,_=variants(self.a);x=self.a.copy();x[4:28,8:40]=255;np.testing.assert_array_equal(variants(x)[0][2],m[2])
 def test_mean(self):np.testing.assert_allclose(variants(self.a)[1],self.a[4:28,8:40].mean(axis=(0,1)))
 def test_dir(self):self.assertEqual(predict(np.array([1,0]),np.array([[0,1],[1,0],[-1,0]]),'F'),[1,0,2])
 def test_stable(self):self.assertEqual(predict(np.zeros(2),np.zeros((8,2)),'A'),list(range(5)))
 def test_noanswer(self):self.assertEqual(predict(np.ones(2),np.empty((0,2)),'I'),[])
 def test_bins(self):
  rows=[[1,2,False,{a:[3,0,0]for a in 'AFIO'}],[1,2,True,{a:[3,int(a=='I'),int(a!='A')]for a in 'AFIO'}]];t,p=rebuild(group(rows));self.assertEqual((t['all']['I']['top1'],t['all']['I']['absent_answers'],p['both']),(1,1,1))

