import unittest,numpy as np
from definitions import *
class Tests(unittest.TestCase):
 def test_short(self):s=definitions(np.zeros((10,2)));self.assertTrue(all((v==-1).all() for v in s.values()))
 def test_still(self):s=definitions(np.zeros((22,2)));self.assertTrue(all((v[10:]==1).all() and (v[:10]<0).all() for v in s.values()))
 def test_missing(self):x=np.zeros((25,2));x[12]=np.nan;s=definitions(x);self.assertTrue(all(np.all(v[12:23]<0) and v[23]==1 for v in s.values()))
 def test_loop(self):u=np.arange(61)%10;s=definitions(np.c_[np.minimum(u,10-u)*.04,np.zeros(61)]);self.assertTrue((s['N'][10:]==1).all() and (s['T'][10:]==0).all())
 def test_pair_once(self):self.assertEqual(paired([(0,9)],[(0,4),(5,9)]),1);self.assertEqual(paired([],[(0,9)]),0)
 def test_endpoint(self):self.assertEqual(paired([(0,8)],[(8,9)]),0);self.assertEqual(paired([(10,20)],[(10,20)]),1)
if __name__=='__main__':unittest.main()

