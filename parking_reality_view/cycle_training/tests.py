from cycle import *
import unittest
class T(unittest.TestCase):
 def test_match(self):self.assertEqual(link([(0,0,10,10)],[(1,0,10,10)]),{0:0})
 def test_miss(self):self.assertEqual(link([(0,0,10,10)],[(100,0,10,10)]),{})
 def test_empty(self):self.assertEqual(link([],[(0,0,2,3)]),{})
 def test_one(self):self.assertEqual(len(link([(0,0,9,9)],[(1,0,9,9),(0,1,9,9)])),1)
 def test_540(self):self.assertEqual(len(offers((1,2,3))),540)
 def test_fair(self):self.assertTrue(all(len(set((q+q)[j:j+6]))==3 for q in offers((1,2,3)) for j in range(6)))
 def test_tie(self):
  m=score_cyc([1,2,3],4,{});z=choose((1,2,3),m);self.assertEqual(z['Q'],(1,2,3,1,2,3));self.assertEqual(z['T'],(1,1,1,1,2,3))
 def test_disappearance(self):
  obs={(1,0):[(0,0,10,10)],(1,15):[(0,0,10,10)]};o,n,links=fragments(obs);self.assertEqual(n,2);self.assertNotEqual(o[1,0],o[1,1]);self.assertEqual(links,0)
if __name__=='__main__':unittest.main()
