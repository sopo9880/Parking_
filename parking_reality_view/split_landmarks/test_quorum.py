import unittest,numpy as np
from quorum import *
class Tests(unittest.TestCase):
 def test_zero(self):self.assertEqual(evidence([],[]),[0,0,0,0])
 def test_radius(self):self.assertEqual(evidence(np.array([[50.,50.]]),np.array([[50.,67.]])),[0,0,0,0])
 def test_dedup(self):a=np.array([[4.,8.],[9.,8.],[635.,390.]]);self.assertEqual(evidence(a,a),[3,2,1,1])
 def test_tie(self):self.assertEqual(best([3,2,3],2,1),-1);self.assertEqual(best([3,2,1],3,1),0)
 def test_opposite(self):c=np.array([[[20,6,5,1]],[[10,4,0,4]],[[0,0,0,0]]]);self.assertEqual(choice(c),[0,0,-1])
 def test_both(self):c=np.array([[[11,6,3,3]],[[9,3,2,1]],[[4,2,1,1]]]);self.assertEqual(choice(c),[0,0,0])
if __name__=='__main__':unittest.main()

