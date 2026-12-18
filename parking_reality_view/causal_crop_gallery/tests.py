import unittest
from gallery import *
class Test(unittest.TestCase):
 def setUp(self):self.rows=[('a','L1',1,0),('b','L1',1,10),('c','L2',1,10),('d','L3',1,20),('e','L9',2,7)]
 def test_latest(self):self.assertEqual(set(recent(self.rows,1,20,1)),{'b','c'})
 def test_edge(self):self.assertEqual(set(recent(self.rows,1,25,1)),{'b','c','d'})
 def test_simultaneous(self):self.assertNotIn('d',recent(self.rows,1,20,600))
 def test_no_future(self):self.assertEqual(recent(self.rows[:3],1,12,600),recent(self.rows,1,12,600))
 def test_nothing(self):self.assertEqual(recent(self.rows,3,55,600),[])
 def test_gap(self):self.assertEqual(recent(self.rows,1,40,1),[])
 def test_empty_rank(self):self.assertTrue(all(not z for z in rank('k',[],{},{}).values()))
 def test_rank(self):
  v={'q':np.array([1.,0]),'a':np.array([0.,1.]),'b':np.array([1.,0])};r=rank('q',['a','b'],v,{'q':10,'a':9,'b':1});self.assertEqual(r['T'],['a','b']);self.assertEqual(r['C'],['b','a'])
 def test_local_group(self):self.assertEqual(recent(self.rows,2,15,10),['e'])
