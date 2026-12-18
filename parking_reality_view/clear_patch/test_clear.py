import unittest,numpy as np
from clear_math import *
class Test(unittest.TestCase):
 def test_area(self):
    m=np.zeros((80,90));m[24:36,27:43]=5;g=np.array([[30,30],[56,51]]);np.testing.assert_array_equal(cover(m,g),[(m[y-12:y+13,x-12:x+13]>0).sum() for x,y in g])
 def test_roi(self):
    g=np.array([[13,13],[54,27]]);np.testing.assert_array_equal(eligible(g,[0,0,100,100],[200,200],(100,100)),[True,False])
 def test_exposure(self):
    prior=np.ones((4,96),int)*100;current=np.zeros(96,int);choices=[a[4] for a in idx_grid()];prior[:,choices]=0
    z=choose(np.zeros(96),prior,current);self.assertEqual(z['H'],choices);self.assertEqual(z['V'],choices);self.assertEqual(z['R'],choices)
 def test_current_override(self):
    prior=np.full((2,96),80);st=np.arange(96);now=np.full(96,100);ids=[q[0] for q in idx_grid()];now[ids]=0;z=choose(st,prior,now);self.assertEqual(z['H'],ids);self.assertTrue(all(i==-1 for i in z['R']))
 def test_boundary(self):
    m=np.zeros((70,70));m[20,20:45]=1;m[21,20:45]=1;m[22,20:33]=1;self.assertEqual(cover(m,np.array([[32,32]]))[0],63)
 def test_partition(self):
    a=idx_grid();self.assertEqual(len(a),16);self.assertEqual(len(set(np.concatenate(a))),96)
if __name__=='__main__':unittest.main()

