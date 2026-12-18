import unittest,numpy as np
from transfer import *
from frozen_join import assign,middle,pairing
class T(unittest.TestCase):
 def test_scale(self):
    b=b'vehicle_id,global_time,global_x,global_y\n1,1000,100,50\n';x,s=timeline(b,1000);np.testing.assert_allclose(x[0,0],[30.48,15.24]);self.assertTrue(np.isnan(x[1,0]).all())
 def test_duplicate(self):
    h=b'vehicle_id,global_time,global_x,global_y\n';x,s=timeline(h+b'1,0,1,2\n1,0,1,2\n',0);self.assertEqual(s['repeated_rows'],1);self.assertTrue(np.isfinite(x[0,0]).all())
 def test_conflict(self):
    h=b'vehicle_id,global_time,global_x,global_y\n';x,s=timeline(h+b'1,0,1,2\n1,0,2,2\n',0);self.assertEqual(s['conflicting_keys'],1);self.assertTrue(np.isnan(x[0,0]).all())
 def test_bad_period(self):
    with self.assertRaises(AssertionError):timeline(b'vehicle_id,global_time,global_x,global_y\n1,70000,3,5\n',0)
 def test_bad_grid(self):
    with self.assertRaises(AssertionError):timeline(b'vehicle_id,global_time,global_x,global_y\n1,100,1,2\n',0)
 def test_missing_end(self):
    x=np.ones((60,4,2));x[5,3]=np.nan;a,aa,b,bb=extract(x,1,'C',np.random.default_rng(2));self.assertEqual(set(a),{0,1,2,3});self.assertEqual(set(b),{0,1,2})
 def test_no_mid(self):
    x=np.ones((60,5,2));s=extract(x,1,'S',np.random.default_rng(1));x[3]=np.nan;z=extract(x,1,'S',np.random.default_rng(1));self.assertTrue(all(np.array_equal(i,j)for i,j in zip(s,z)))
 def test_assignment(self):
    self.assertEqual(assign(np.array([[0.,1.],[1.,0.]])).tolist(),[0,1]);self.assertEqual(assign(np.full((1,1),12.)).tolist(),[-1])
 def test_midpoint(self):np.testing.assert_allclose(middle(np.array([[0.,0],[2,0]]),np.array([[10.,0],[12,0]])),[6,0])
 def test_match(self):
    a=np.array([[[-1.,0],[0,0]],[[6.,0],[5,0]]]);b=np.array([[[1.,0],[0,0]],[[4.,0],[5,0]]]);z=pairing(a,b);self.assertEqual(z['N'].tolist(),[0,1]);self.assertEqual(z['V'].tolist(),[1,0])
 def test_grid(self):self.assertEqual(list(range(1,55,6)),[1,7,13,19,25,31,37,43,49])
if __name__=='__main__':unittest.main()
