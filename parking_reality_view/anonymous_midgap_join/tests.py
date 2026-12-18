import unittest,numpy as np
from join import *
def tracks(rows):return np.asarray(rows,float).reshape(-1,2,2)
class T(unittest.TestCase):
 def test_empty(self):
    a=tracks([]);self.assertEqual(pairing(a,a)['V'].shape,(0,))
 def test_missing_end(self):self.assertEqual(assign(np.empty((3,0))).tolist(),[-1]*3)
 def test_distance_limit(self):self.assertEqual(assign(np.array([[12.,14.]])).tolist(),[-1])
 def test_real_best(self):self.assertEqual(assign(np.array([[.8,.9],[.7,2.]])).tolist(),[1,0])
 def test_no_dupes(self):
    z=assign(np.array([[1.],[1.1]]));self.assertEqual(z.tolist(),[0,-1])
 def test_travelling(self):
    a=tracks([[[-1,0],[0,0]],[[6,0],[5,0]]]);b=tracks([[[1,0],[0,0]],[[4,0],[5,0]]]);z=pairing(a,b);self.assertEqual(z['N'].tolist(),[0,1]);self.assertEqual(z['V'].tolist(),[1,0]);self.assertEqual(z['U'].tolist(),[1,0])
 def test_tie(self):
    a=tracks([[[0,0],[0,0]]]);b=tracks([[[1,0],[1,0]],[[1,0],[1,0]]]);self.assertEqual(pairing(a,b)['U'].tolist(),[-1])
 def test_mid(self):
    a=tracks([[[-1,0],[0,0]]])[0];b=tracks([[[4,0],[5,0]]])[0];np.testing.assert_allclose(middle(a,b),[2,0])
 def test_valid(self):
    with self.assertRaises(ValueError):fields(np.array([[[np.nan,1],[1,2]]]))
 def test_anonymous_reorder(self):
    a=tracks([[[0,0],[1,0]],[[10,0],[9,0]]]);b=tracks([[[5,0],[6,0]],[[5,0],[4,0]]]);r=pairing(a,b)['V'];np.testing.assert_array_equal(1-pairing(a[::-1],b[::-1])['V'][::-1],r)
 def test_hide_interior(self):
    x=np.ones((40,20,2));r=observed(x,5,'S',np.random.default_rng(173));x[15]=np.nan;s=observed(x,5,'S',np.random.default_rng(173));self.assertTrue(all(np.array_equal(t,u)for t,u in zip(r,s)));self.assertLess(len(r[2]),20)
if __name__=='__main__':unittest.main()
