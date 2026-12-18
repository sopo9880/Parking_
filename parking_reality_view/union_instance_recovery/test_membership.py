import unittest
from membership import *
def m(coords):
 a=np.zeros((14,20),np.uint8)
 for x,y,w,h in coords:a[y:y+h,x:x+w]=1
 return a
class Membership(unittest.TestCase):
 def test_empty(self):
    v=measure([], (14,20));self.assertEqual(v['R_exact_frames'],1)
 def test_empty_one(self):
    v=measure([m([])],(14,20));self.assertEqual(v['R_exact_frames'],1);self.assertEqual(v['E_nonempty'],0)
 def test_single(self):
    v=measure([m([(1,2,5,4)])],(14,20));self.assertTrue(all(v[k+'_exact']==1 for k in 'KCEXR'))
 def test_overlap_missing(self):
    v=measure([m([(1,2,4,4)]),m([(3,2,4,4)])],(14,20));self.assertEqual(v['extra_owners'],8);self.assertGreaterEqual(v['E_fn'],8)
 def test_shared_seed(self):
    a=m([(2,1,4,6)]);v=measure([a,a],a.shape);self.assertEqual(v['E_exact'],1);self.assertEqual(v['X_exact'],2);self.assertEqual(v['C_exact'],0)
 def test_separate(self):
    a=m([(1,2,4,4)]);b=m([(10,2,4,4)]);v=measure([a,b],a.shape);self.assertEqual(v['C_exact'],2)
 def test_unseeded_fragment(self):
    a=m([(0,0,3,3),(11,8,2,2)]);v=measure([a],a.shape);self.assertEqual(v['E_fn'],4);self.assertEqual(v['X_fn'],0)
 def test_box_other(self):
    a=m([(1,1,3,3),(9,6,2,2)]);b=m([(6,4,2,2)]);v=measure([a,b],a.shape);self.assertEqual(v['X_fp'],4);self.assertEqual(v['R_fp'],0)
 def test_trailing(self):
    with self.assertRaises(ValueError):decode('K',encode([], (5,6))['K']+b'!')
 def test_public_sizes(self):
    a=m([(0,1,4,6)]);b=m([(2,2,4,8)]);v=measure([a,b],a.shape);self.assertEqual(v['H_bytes'],min(v['K_bytes'],v['R_bytes'])+1)
 def test_random_shapes(self):
    rng=np.random.default_rng(123)
    for _ in range(12):
       a=[(rng.random((7,13))<p).astype(np.uint8)for p in (.15,.24,.08)];v=measure(a,a[0].shape);self.assertEqual(v['K_exact_frames']+v['R_exact_frames'],2)

