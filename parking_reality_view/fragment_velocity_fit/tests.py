import unittest,numpy as np
from fit import *
class T(unittest.TestCase):
 def setUp(self):self.z=np.array([[[2+3*t/5,4-1*t/5]for t in range(6)]])
 def test_linear(self):
    for start,idx in ((True,5),(False,0)):
       q=approx(self.z,start);np.testing.assert_allclose(q['F'][0],self.z[:,idx]);np.testing.assert_allclose(q['F'][1],[[3,-1]])
 def test_two(self):
    self.z[:,1:5]=np.nan;q=approx(self.z,True)
    for a in 'RF':np.testing.assert_allclose(q[a][0],q['B'][0]);np.testing.assert_allclose(q[a][1],q['B'][1])
 def test_polyfit(self):
    z=self.z.copy();z[0,2,0]+=1.1;z[0,3]=np.nan;q=approx(z,True);i=np.isfinite(z[0,:,0]);b=np.polyfit(np.arange(6)[i]/5,z[0,i],1);np.testing.assert_allclose(q['F'][1][0],b[0]);np.testing.assert_allclose(q['F'][0][0],b[0]+b[1])
 def test_shift(self):
    z=self.z+[19,100];q=approx(z,True);np.testing.assert_allclose(q['F'][1],[[3,-1]]);np.testing.assert_allclose(q['F'][0],self.z[:,5]+[19,100])
 def test_bad_end(self):
    self.z[0,5,1]=np.nan
    with self.assertRaises(AssertionError):approx(self.z,False)
 def test_empty(self):
    q=approx(np.empty((0,6,2)),False);self.assertEqual(q['F'][0].shape,(0,2))
 def test_outside(self):
    x=np.ones((300,16,2));q=fragments(x,5,'W',101);x[6:25]=np.nan;v=fragments(x,5,'W',101);self.assertTrue(all(np.array_equal(a,b)for a,b in zip(q,v)))
 def test_same_subset(self):
    x=np.ones((300,50,2));w=fragments(x,5,'W',1);d=fragments(x,5,'D',1);self.assertTrue(np.array_equal(w[2],d[2]));self.assertFalse(np.array_equal(w[3],d[3]))
 def test_link(self):
    a=(np.array([[0.,0],[5.,0]]),np.array([[1.,0],[-1.,0]]));b=(np.array([[1.,0],[4.,0]]),np.array([[-1.,0],[1.,0]]));self.assertEqual(link(a,b).tolist(),[1,0]);np.testing.assert_allclose(midpoint(a,b,0,1),[2,0])
 def test_table(self):
    txt=b'vehicle_id,global_time,global_x,global_y\n1,200,10,20\n1,400,1,2\n1,400,2,2\n';x,d=timeline(txt,0);self.assertEqual(d['conflicts'],1);np.testing.assert_allclose(x[1,0],[3.048,6.096]);self.assertTrue(np.isnan(x[2,0]).all())
 def test_time(self):self.assertEqual(len(range(5,275,30)),9)
if __name__=='__main__':unittest.main()
