import unittest,numpy as np
from portal import *
class T(unittest.TestCase):
 def test_cent_empty(self):self.assertEqual(clusters([]).shape,(1,2))
 def test_determinism(self):
    x=np.array([[0,0],[.1,.1],[2,2],[9,10],[9,11]]);np.testing.assert_allclose(clusters(x),clusters(x[::-1]))
 def test_clusters(self):
    c=clusters([[0,0],[1,1],[10,10]],2);self.assertNotEqual(classify(np.array([0,0]),c),classify(np.array([10,10]),c))
 def test_edge(self):
    a=(1,1,100,0);b=[(2,2,100,0),(3,2,10,1),(4,1,99,2),(5,3,9,2)];self.assertEqual(candidate(a,b),[(3,90,(2,1,5),(1,0))])
 def test_lag(self):
    a=(1,1,100,0);b=[(2,2,85,1),(3,2,84,1)];self.assertEqual([s[2][-1]for s in candidate(a,b)],[0,1])
 def test_orders(self):
    z=[(5,8,(1,2,0),(0,1)),(4,3,(3,2,0),(1,0))];m=({(1,2,0):2.},{},{},{});r=ranked(z,m);self.assertEqual(r['N'],[4,5]);self.assertEqual(r['T'],[5,4]);self.assertEqual(r['P'],r['T'])
 def test_label_invariance(self):
    a=[(1,1,100,0)];b=[(2,2,80,0)];x=train(a,b,0,270,{1:10,2:10});y=train(a,b,0,270,{1:10,2:12});self.assertEqual(x[:2],y[:2]);self.assertNotEqual(x[2:],y[2:])
 def test_topology(self):
    a=[(1,1,100,0)];b=[(2,2,80,0)];x,_=hist(a,b,0,270);self.assertEqual(x[2,1,1],1);self.assertEqual(x[2,1,1,0,0],1)
 def test_bound(self):
    ev=[(0,1,0,1,(.1,.1),(.2,.2)),(1,3,100,102,(.3,.3),(.4,.4))];(i,e),cc=events(ev,(1,2),0,270);self.assertEqual(i,[]);self.assertEqual(len(e),1)
 def test_split(self):
    raw=np.array([[1,7,t,1,2,3,4]for t in (1,7,99,105)]);r,g=make(raw);self.assertEqual(len(r),2);self.assertEqual(len(set(g.values())),1)
 def test_zero(self):self.assertEqual(ranked([],({},{},{},{})),{k:[]for k in ARMS})
if __name__=='__main__':unittest.main()
