from control import *
import unittest
class Test(unittest.TestCase):
 def setUp(self):self.q=(1,900,40,9);self.g=np.array([[1,900,40,9],[1,899,40,3],[2,900,41,4],[1,820,31,4],[3,1800,77,5],[2,898,77,3]],dtype=np.int64)
 def test_copy(self):self.assertEqual(ranks(self.q,self.g)['K'],(1,[0]))
 def test_two_copies(self):self.assertEqual(ranks(self.q,np.vstack((self.g,self.g[0])))['K'],(0,[]))
 def test_naive(self):self.assertEqual(ranks(self.q,self.g)['A'][1][0],0)
 def test_block_copy(self):self.assertEqual(ranks(self.q,self.g)['B'][1][0],1)
 def test_block_neighbors(self):self.assertEqual(ranks(self.q,self.g)['W'][1][0],3)
 def test_other_camera(self):self.assertEqual(ranks(self.q,self.g)['X'][1][0],2)
 def test_clock(self):self.assertEqual(ranks(self.q,self.g)['Y'][1][0],4)
 def test_empty(self):self.assertEqual(ranks(self.q,self.g[self.g[:,0]==1])['X'],(0,[]))
 def test_crc_order(self):
  g=np.array([[1,940,77,30],[1,860,75,2]],np.int64);self.assertEqual(ranks(self.q,g)['A'][1],[1,0])
