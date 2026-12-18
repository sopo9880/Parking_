import unittest
from appearance import *
class Tests(unittest.TestCase):
 def test_shape(self):self.assertEqual(coarse(Image.new('RGB',(37,62),'red')).shape,(48,3))
 def test_hist_norm(self):self.assertAlmostEqual(float(sum(hist(np.array([[0,1,2],[255,250,12]]))**2)),1.)
 def test_black(self):self.assertEqual(np.count_nonzero(hist(np.zeros((48,3)))),1)
 def test_permute(self):
  a=np.random.default_rng(8).integers(0,256,(48,3));self.assertTrue(np.array_equal(hist(a),hist(a[::-1])))
 def test_shift(self):
  a=np.ones((48,3))*62;b=a+80;o=fit([(1,a),(2,b)]);self.assertTrue(np.array_equal(hist(a+o[1]),hist(b+o[2])))
 def test_ranks(self):
  f={a:np.array([[0],[2],[1]])for a in ARMS};self.assertEqual(ranks(f,['v','z','y'],[1,2],0)['A'],[2,1])
 def test_tie(self):
  f={a:np.array([[0],[1],[1]])for a in ARMS};self.assertEqual(ranks(f,['v','z','y'],[1,2],0)['A'],[2,1])
 def test_same(self):
  a=np.random.default_rng(34).integers(0,256,(48,3));x=features(1,a,.4,{1:np.zeros(3)});self.assertTrue(np.array_equal(x['D'],x['H']))
 def test_not_location(self):
  im=Image.new('RGB',(120,80),'green');other=im.copy();other.paste('red',(0,0,10,80));self.assertTrue(np.array_equal(coarse(im),coarse(other)))
