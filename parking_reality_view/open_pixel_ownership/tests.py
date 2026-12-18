import unittest
from tree import *
class T(unittest.TestCase):
 def test_rad0(self):
  a=np.array([[0,1],[1,0]]);self.assertEqual(density(integral(a),3,4,np.array([3,4,5]),np.array([4,4,5]),0).tolist(),[0.,1.,0.])
 def test_pad(self):self.assertAlmostEqual(density(integral(np.ones((2,2),int)),0,0,np.array([0]),np.array([0]),1)[0],4/9)
 def test_empty(self):self.assertEqual(density(integral(np.empty((0,0))),0,0,np.array([100]),np.array([0]),2).tolist(),[0.])
 def test_swap(self):
  x=np.arange(30).reshape(3,10);np.testing.assert_array_equal(swap(swap(x)),x);np.testing.assert_array_equal(swap_y(swap_y(np.arange(3))),np.arange(3))
 def test_leaf(self):
  x=np.zeros((100,10));t=fit(x,np.zeros(100,int),[0]);self.assertEqual(t,{'p':[1.,0.,0.]})
 def test_split(self):
  x=np.ones((300,10));x[:150,0]=0;y=np.r_[np.zeros(150,int),np.ones(150,int)];t=fit(x,y,[0]);np.testing.assert_array_equal(posterior(t,x).argmax(1),y)
 def test_symmetry(self):
  t={'f':0,'cut':.5,'l':{'p':[1,0,0]},'r':{'p':[0,1,0]}};x=np.zeros((2,10));x[1,0]=1;np.testing.assert_array_equal(pred(t,swap(x)),swap_y(pred(t,x)))
 def test_abstention(self):
  self.assertEqual(pred({'p':[.5,.5,0]},np.zeros((1,10))).tolist(),[2]);self.assertEqual(pred({'p':[0.,0.,1.]},np.zeros((1,10))).tolist(),[2])
 def test_counts(self):
  v=measures(np.array([[1,2,3],[4,5,6],[7,8,9]]));self.assertEqual((v['n'],v['own'],v['assign'],v['false_owner'],v['correct_owner'],v['correct']),(45,21,27,15,6,15))

