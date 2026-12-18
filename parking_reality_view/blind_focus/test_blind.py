import unittest
from blind import *
class TestBlind(unittest.TestCase):
 def setUp(self):self.x=np.random.default_rng(15).integers(0,256,(128,192),np.uint8)
 def test_tie(self):self.assertFalse(compare([0,0,5,5]).any())
 def test_opposite(self):self.assertEqual(compare([1,5,8,1]).tolist(),[True,False,False,True])
 def test_threshold(self):self.assertFalse(compare([.65,1,.65,1]).any())
 def test_derivative(self):self.assertTrue(np.allclose(energy(self.x),plain(self.x)))
 def test_side(self):
    for s,keep in [(0,slice(96,None)),(1,slice(None,96))]:self.assertTrue(np.array_equal(degrade(self.x,s,1)['B'][:,keep],self.x[:,keep]))
 def test_seed(self):self.assertTrue(np.array_equal(degrade(self.x,1,9)['D'],degrade(self.x,1,9)['D']));self.assertFalse(np.array_equal(degrade(self.x,1,9)['X'],degrade(self.x,1,5)['X']))
 def test_ceiling(self):
    for a,y in degrade(self.x,1,2).items():self.assertTrue(all(z.sum()<=2 for z in rules(y,True).values()))
if __name__=='__main__':unittest.main()

