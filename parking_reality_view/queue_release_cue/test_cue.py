import unittest
from cue import *
from qle_stats import measures
class Cues(unittest.TestCase):
 def test_front_and_rear(self):
    h=np.zeros((6,3,2));h[:,1,0]=np.linspace(5,6,6);h[:,2,0]=-5
    self.assertEqual(neighbor(h,0,np.array([1,0]),1),(True,True));self.assertEqual(neighbor(h,0,np.array([1,0]),-1),(False,True))
 def test_side_excluded(self):
    h=np.zeros((6,2,2));h[:,1]=[5,4];self.assertEqual(neighbor(h,0,np.array([1,0]),1),(False,False))
 def test_missing_leader(self):
    h=np.zeros((6,2,2));h[:,1]=[5,0];h[3,1]=np.nan;self.assertEqual(neighbor(h,0,np.array([1,0]),1),(False,False))
 def test_causality(self):
    x=np.zeros((101,1,2));x[:45,0,0]=np.linspace(-4,0,45);a=cases(x[:71],1);self.assertEqual([v for v in cases(x,1)if v['t']<71],a);self.assertEqual(len(a),1)
 def test_missing_future(self):
    self.assertIsNone(truth(np.zeros((15,1,2)),dict(t=0,j=0,u=[1,0])))
 def test_forward_only(self):
    x=np.zeros((16,1,2));x[-1,0]=[0,10];c=dict(t=0,j=0,u=[1,0]);self.assertEqual(truth(x,c),0);x[-1,0]=[1,0];self.assertEqual(truth(x,c),1)
 def test_unseen_cell(self):
    c=dict(s=0,l=0,r=0);_,p=train([(c,1),(c,0)]);self.assertEqual(predict(dict(s=1,l=1,r=1),p)['J'],.5)
 def test_ties(self):
    c=dict(s=0,l=0,r=0);_,p=train([(c,1),(c,0)]);m=measures({'000':[2,1]},p);self.assertEqual(m['C']['ap'],.5);self.assertEqual(m['C']['brier'],.25)
if __name__=='__main__':unittest.main()
