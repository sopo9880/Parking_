import unittest,numpy as np
from dwell import *
class Tests(unittest.TestCase):
 def test_chunks(self):self.assertEqual(chunks([0,1,1,0,1]),[(1,2),(4,4)])
 def test_unknown(self):x=np.array([[0.,0],[np.nan,np.nan],[0.,0],[0.,0]]);self.assertEqual(state(x).tolist(),[-1,-1,-1,1])
 def test_endpoint(self):s=np.array([1,1,0,1,1,0,1]);ix,ev,c=truth(s);self.assertEqual(c,2);self.assertEqual(ev[3],(2,True))
 def test_motion(self):t=np.array([0,25,50,75]);s=np.array([0,1,1,0]);x=np.array([[0,0],[0,0],[.26,0],[1,0]]);q,k=propose(t,x,s);self.assertTrue(q[0][-1]);self.assertEqual(k,0)
 def test_slow_allowed(self):t=np.arange(4)*25;x=np.array([[0,0],[0,0],[.25,0],[1,0]]);s=np.array([0,1,1,0]);self.assertFalse(propose(t,x,s)[0][0][-1]);self.assertEqual(propose(t,x,np.array([-1,1,1,0]))[1],1)
 def test_hidden_return(self):
    a=np.zeros((76,2));a[0:26,0]=1-np.arange(26)/25;a[25:28,0]=0;a[52:,0]=np.arange(24)/25;b=a.copy();b[30:46,0]=[min(j,15-j)*.07 for j in range(16)];ts=np.array([1,27,51,75]);sa,sb=state(a),state(b);self.assertTrue(np.array_equal(sa[ts],sb[ts]) and np.array_equal(a[ts],b[ts]));self.assertEqual(propose(ts,a[ts],sa[ts]),propose(ts,b[ts],sb[ts]));self.assertFalse(propose(ts,b[ts],sb[ts])[0][0][-1]);self.assertTrue(all(sa[27:52]==1) and any(sb[27:52]==0))
if __name__=='__main__':unittest.main()

