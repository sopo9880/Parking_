import unittest
from types import SimpleNamespace
from own import *
from independent import audit
class T(unittest.TestCase):
 def test_clip(self):
  a=np.array([-10.,-3.,9.,6.]);x,y=grid(a,a,(5,5));self.assertEqual(x.tolist(),[0,2,4]*3);self.assertEqual(y.tolist(),[0,0,0,2,2,2,4,4,4])
 def test_edge(self):
  x,y=grid(np.array([.5,.5,2.5,2.5]),np.array([2.5,0,8,8]),(8,8));self.assertEqual(len(x),0)
 def test_aspect(self):self.assertEqual([asp(np.array([0.,0.,n,1]))for n in [.84,.85,1.3,2.]],[0,1,2,3])
 def test_tie(self):
  a=np.array([0.,0.,10.,10.]);u=decide(a,a,np.array([2]),np.array([2]),np.array([False]),np.array([False]),np.ones((4,16,16)));self.assertEqual(u[:,0].tolist(),[0,0,0,0,2])
 def test_mask(self):
  a=np.array([0.,0.,10.,10.]);u=decide(a,a,np.array([2,4]),np.array([2,4]),np.array([False,True]),np.array([True,True]),np.ones((4,16,16)));self.assertEqual(u[4].tolist(),[1,2]);self.assertEqual(u[3].tolist(),[1,0])
 def test_patch(self):
  q=SimpleNamespace(x=4,y=5,r=6,b=7,p=np.eye(2,dtype=np.uint8));self.assertEqual(vals(q,np.array([4,5,6,3,4]),np.array([5,6,6,5,6])).tolist(),[True,True,False,False,False])
 def test_encode(self):
  for i in range(240):
   r,arms=decode(i);self.assertEqual(i,int(encode(r,arms)))
 def test_hist(self):
  r=np.arange(1,241);v=totals(r);u=audit({'x':{'hist':r,'flow':{}}});self.assertEqual(v['domain'],u['domain']);self.assertEqual(v['arms'],u['arms'])
 def test_absent(self):
  h=[0]*240;h[int(encode(2,(0,1,0,0,2)))]=7;s=audit({'x':{'hist':h,'flow':{}}});self.assertEqual(s['arms']['M']['neither_assigned'],0);self.assertEqual(s['arms']['H']['neither_assigned'],7)

