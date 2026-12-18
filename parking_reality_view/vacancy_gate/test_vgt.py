import unittest,numpy as np
from witness import assoc,gates,edges
from vgt_stats import precision
class Test(unittest.TestCase):
 def test_no_witness(self):
    o=gates([.1,.5],[set(),set()],[set(),set()]);self.assertTrue(o['B'][0]);self.assertFalse(o['U'].any());self.assertFalse(o['Q'].any())
 def test_dates(self):
    p=[{1,2},{3},{1,2}];n=[{1,2},{5},{6}];o=gates([.2,.2,.4],p,n);np.testing.assert_array_equal(o['U'],[False,False,True]);np.testing.assert_array_equal(o['Q'],[True,False,False])
 def test_abstention(self):
    o=gates([.51],[{1,2}],[{5}]);self.assertFalse(any(v[0] for v in o.values()))
 def test_assignment(self):
    p=np.array([[0.,0.],[3.,0.]]);b=np.array([[-2,-2,2,2],[1,-2,5,2]]);self.assertEqual(set(assoc(p,b)),{(0,0),(1,1)})
 def test_bounded(self):
    p=np.array([[5.,0.]]);b=np.array([[-50,-50,50,50]]);self.assertEqual(assoc(p,b),[])
 def test_undefined(self):
    self.assertIsNone(precision(dict(reports=0,empty=0)))
if __name__=='__main__':unittest.main()

