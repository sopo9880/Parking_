import unittest
from route_math import *
class Test(unittest.TestCase):
 def test_sum(self):
    for x in np.arange(5)/8:
        for y in np.arange(5)/8:self.assertAlmostEqual(weights(x,y).sum(),36.)
 def test_quads(self):np.testing.assert_allclose(sum(weights(x,y) for x in [0,.5] for y in [0,.5]),np.ones((9,16)))
 def test_peaks(self):
    z=np.zeros((9,16));z[8,15]=10;r=routes([],z,(360,640),2);self.assertEqual(r['D'],(.5,.5));self.assertEqual(r['W'],(.5,.5));self.assertEqual(r['B'],(0,.5))
 def test_small(self):
    r=routes([[350,195,355,200]],np.zeros((9,16)),(360,640),0);self.assertEqual(r['Y'],(.5,.5))
 def test_tie(self):self.assertEqual(routes([],np.zeros((9,16)),(360,640),3)['W'],(0.,0.))
 def test_geom(self):
    core,crop=geom(.25,.125,360,640);self.assertEqual(core,(160,45,480,225));self.assertTrue(all(np.array(crop[:2])<=core[:2]));self.assertTrue(all(np.array(crop[2:])>=core[2:]))
if __name__=='__main__':unittest.main()

