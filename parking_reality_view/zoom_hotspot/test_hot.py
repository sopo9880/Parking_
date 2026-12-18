import unittest
from hot_math import *
class Test(unittest.TestCase):
 def test_quads(self):
    b=np.array([[5,5,9,9],[55,5,58,8],[5,55,8,58],[53,53,59,59]]);np.testing.assert_array_equal(ids(b,[100,100]),range(4))
 def test_half(self):np.testing.assert_array_equal(ids([[48,48,52,52]],[100,100]),[3])
 def test_empty(self):self.assertEqual(len(ids([],[100,100])),0)
 def test_training(self):self.assertEqual(best([[0,1,8,0],[0,4,0,1]]),2)
 def test_wrong(self):
    for c in list(CAMS)+['pucpr','ufpr04']:self.assertNotEqual(c,donor(c))
 def test_oracle(self):self.assertEqual(oracle([0,3,1,3]),1)
if __name__=='__main__':unittest.main()

