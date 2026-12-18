from spi_stats import mix,calc,ARMS
import unittest
from itertools import product
class PanelMix(unittest.TestCase):
 def test_orig(self):self.assertEqual(mix([4,3,2],[3,2,1],8,7,0)['O'],[4,3,2])
 def test_group(self):self.assertEqual(mix([4,3,2],[3,2,1],8,7,1)['M'],[3,2,1])
 def test_high(self):self.assertEqual(mix([4,3,2],[3,2,1],8,7,2)['S'],[4,3,8])
 def test_joint(self):self.assertEqual(mix([4,3,2],[3,2,1],8,7,1)['J'],[3,7,1])
 def test_high_raw(self):self.assertEqual(mix([4,3,2],[3,2,1],8,7,1)['X'],[3,8,1])
 def test_slot(self):
    with self.assertRaises(ValueError):mix([1,2,3],[1,2,3],1,1,-1)
 def test_no_value_change(self):
    for z in product(range(3),repeat=3):
       for k in range(3):self.assertTrue(all(v==list(z)for v in mix(z,z,z[k],z[k],k).values()))
 def test_boxes_no_mixing(self):
    z=[[[0,0,1,1]],[],[[2,2,3,3]]];h=[[4,4,5,5]]
    self.assertEqual(mix(z,[[],[],[]],h,[],0)['X'],[h,[],[]]);self.assertEqual(z[0],[[0,0,1,1]])
 def test_public_denominator(self):
    x={a:dict(ae=2,joint=0,false_change=0,p20=0)for a in ARMS};v={a:{'u':dict(pred=4,gt=10,t50=3,t75=1),'v':dict(pred=3,gt=6,t50=2,t75=1)}for a in ARMS};q=calc(dict(field=x,public=v));self.assertEqual(q['public']['J']['all']['f50'],10/23);self.assertFalse(q['criteria'][1])

