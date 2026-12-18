from swap import *
import unittest
class T(unittest.TestCase):
 def test_empty(self):self.assertEqual(pairs([],[],.3),{})
 def test_tangent(self):self.assertEqual(pairs([[0,0,2,2]],[[2,0,4,2]],.3),{})
 def test_half(self):self.assertEqual(pairs([[0,0,10,10]],[[0,0,5,10]],.5),{0:0})
 def test_ono(self):self.assertEqual(len(pairs([[0,0,10,10]]*2,[[0,0,10,10]],.3)),1)
 def test_envelope(self):
  q=np.zeros((9,7),bool);q[3:6,2:5]=True;self.assertEqual(envelope(q,[]),([2,3,5,6],False))
 def test_fallback(self):self.assertEqual(envelope(np.zeros((5,5)),[0,0,1,2]),([0.,0.,1.,2.],True))
 def test_average(self):
  r,_=alternatives([[0,0,10,10]],[[2,0,12,10]],[[3,0,11,10]]);self.assertEqual(r['B'].tolist(),[[1.,0.,11.,10.]])
 def test_preserve(self):
  r,_=alternatives([[0,0,1,1]],[],[]);self.assertTrue(all(r[a].tolist()==r['O'].tolist() for a in 'XBM'))
if __name__=='__main__':unittest.main()
