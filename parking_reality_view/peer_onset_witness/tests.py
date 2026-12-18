from onset import *
import unittest
class T(unittest.TestCase):
 def test_nofuture(self):self.assertIsNone(latest([12],11))
 def test_maxage(self):self.assertEqual(latest([12],17),12);self.assertIsNone(latest([12],18))
 def test_pair_gap(self):self.assertEqual(pairs([1,11,46,82]),[(1,11),(11,46)])
 def test_own(self):self.assertEqual(decide(False,True,[],{},{}),(True,True,True,True,False))
 def test_change(self):self.assertEqual(decide(False,False,[(1,1)],{1:(set(),{1})},{1:4}),(False,True,True,False,True))
 def test_already(self):self.assertEqual(decide(False,False,[(1,1)],{1:({1},{1})},{1:4})[:3],(False,True,False))
 def test_mixed(self):self.assertEqual(decide(False,False,[(1,1),(2,2)],{1:(set(),{1}),2:(set(),set())},{1:3,2:3})[1:3],(False,False))
 def test_dup(self):self.assertEqual(evidence([(1,1),(1,1)],{1:(set(),{1})},{1:3}),(True,True,True))
 def test_unknown(self):self.assertEqual(decide(False,False,[(1,1)],{},{1:2}),(False,False,False,False,False))
 def test_packet(self):self.assertEqual(peer_state({(2,'d'):{11:{1},26:{2}}},[1,2,3],1,'d',12,27),{2:({1},{2})})
 def test_no_stale(self):self.assertEqual(peer_state({(2,'d'):{11:{1},26:{2}}},[1,2],1,'d',18,27),{})
if __name__=='__main__':unittest.main()
