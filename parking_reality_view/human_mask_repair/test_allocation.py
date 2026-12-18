import unittest,itertools
from allocation import *
class Allocation(unittest.TestCase):
 def test_bound(self):
    for k in 'DS':
       li,z,b=select([10,6,5],[1.,.9,.6],k);self.assertEqual(z,sum([10,6,5][i]for i in li));self.assertLessEqual(z,b)
 def test_no_items(self):self.assertEqual(select([],[],'D'),([],0,0))
 def test_equal(self):self.assertEqual(select([2,2,2,2],[1]*4,'D'),([0,1],4,4))
 def test_free_or_large(self):self.assertEqual(select([0,21],[0,1],'D'),([],0,10))
 def test_order(self):
    self.assertEqual(select([8,3,3,2],[.1,.9,.8,.4],'D')[0],[1,2,3]);self.assertEqual(select([8,3,3,2],[.1,.9,.8,.4],'S')[0],[0])
 def test_directed(self):
    a=np.eye(3,dtype=np.uint8);b=np.ones((3,3),np.uint8);co,ga=costs([a],[b]);self.assertGreater(co[0],4);self.assertAlmostEqual(ga[0],6/9)
 def test_no_extra(self):
    a=np.eye(3,dtype=np.uint8);self.assertEqual(costs([a],[a]),([0],[0.]))
 def test_non_superset(self):
    with self.assertRaises(ValueError):costs([np.ones((1,1),np.uint8)],[np.zeros((1,1),np.uint8)])
 def test_collision(self):self.assertEqual(len(hits(np.array([[.8,.7],[.75,.1]]),.6)),2)
 def test_empty(self):self.assertFalse(hits(np.empty((0,3)),.75))
 def test_exhaustive(self):
    for bits in itertools.product([0.,1.],repeat=4):
        m=np.array(bits).reshape(2,2);r=max(sum(m[i,j]for i,j in enumerate(js))for js in itertools.permutations([0,1]));self.assertEqual(len(hits(m,.75)),r)

