import unittest,numpy as np
from geopath import *
class T(unittest.TestCase):
 def test_quota(self):
  s=np.array([1,1,1,0,0]);m=np.array([2,4,8,3,2]);a=np.array([1,-1,-1,0,-1]);self.assertEqual(quota(a,s,m).tolist(),[-1,-1,1,0,-1]);self.assertEqual(quota(a,s,m,False).tolist(),[-1,1,1,-1,-1])
 def test_quota_empty(self):self.assertFalse((quota(np.array([-1]),np.array([1]),np.array([1]))>=0).any())
 def test_tie(self):self.assertEqual(quota(np.array([-1,1]),np.array([1,1]),np.array([1,1])).tolist(),[1,-1])
 def pack(self):
  u=np.array([[6,6,6,6,11,11,11]]*2);b=np.where(u==6,11,6);m=np.ones(u.shape);m[:,[0,6]]=4;z=np.zeros_like(u);rgb=np.zeros((*u.shape,3));return u,b,m,z,rgb
 def test_horizon(self):
  q=self.pack();d=grid(*q);self.assertFalse(any(len(s) for s in d[-1]))
 def graph(self):return (1,7),np.arange(6),np.arange(1,7),np.ones(6),[np.array([0]),np.array([6])]
 def test_both(self):
  g=self.graph();out=answer(*g,np.array([2,6,10]),1,14,np.array([1,0,0]));self.assertEqual(out.tolist(),[1,-1,0])
 def test_absent(self):
  a,b,c,d,s=self.graph();self.assertEqual(answer(a,b,c,d,[s[0],np.array([])],np.array([2]),1,14,np.array([1])).tolist(),[-1])
 def test_edge(self):
  a,b,c,d,s=self.graph();d[0]=100;self.assertEqual(answer(a,b,c,d,s,np.array([2]),1,14,np.array([1])).tolist(),[-1])
 def test_disconnect(self):
  a,b,c,d,s=self.graph();self.assertEqual(answer(a,b[:-1],c[:-1],d[:-1],s,np.array([2]),1,14,np.array([1])).tolist(),[-1])
if __name__=='__main__':unittest.main()

