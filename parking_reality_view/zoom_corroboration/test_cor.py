import unittest
from cor_math import *
class Test(unittest.TestCase):
 def test_iou(self):
    self.assertAlmostEqual(iou([[0,0,2,2]],[[1,0,3,2]])[0,0],1/3)
 def test_onevote(self):
    a=np.array([[0,0,4,4],[.1,.1,4,4]]);sel=selections(a,[.8,.9],[[0,0,4,4]]);self.assertEqual(len(sel['B']),1);self.assertEqual(len(sel['Q']),1);self.assertEqual(sel['B'][0],0);self.assertEqual(sel['Q'][0],1)
 def test_empty(self):self.assertEqual(len(selections([],[],[])['Q']),0)
 def test_ties(self):
    a=[[0,0,4,4],[10,0,14,4]];z=selections(a,[.7,.7],a[1:]);self.assertEqual(z['Q'].tolist(),[0])
 def test_screen(self):
    a,s=clean([[0,0,3,4],[1,1,2,2],[0,0,3,4]],[.8,.4,.7],(0,0,20,20),(0,0,20,20),[]);self.assertEqual(len(a),1);self.assertEqual(s.tolist(),[.8])
 def test_half(self):
    z=selections([[0,0,2,2],[4,4,6,6]],[.499,.5],[]);self.assertEqual(z['T'].tolist(),[1])
if __name__=='__main__':unittest.main()

