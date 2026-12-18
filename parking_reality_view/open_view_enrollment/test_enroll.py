import unittest
from enroll import *
TH={'T':.3,'J':.1,'Q':.2}
class OpenViews(unittest.TestCase):
 def test_forced(self):self.assertEqual(predict([[.35,.4,.42],[.7,.8,.9]],TH)['F'],0)
 def test_no_single(self):self.assertEqual(predict([[.15,.4,.42],[.7,.8,.9]],TH)['V'],-1)
 def test_two(self):self.assertEqual(predict([[.15,.19,.42],[.7,.8,.9]],TH)['V'],0)
 def test_two_slots(self):self.assertEqual(predict([[.15,.19,.42],[.1,.18,.9]],TH)['V'],-1)
 def test_tie(self):self.assertEqual(predict([[.05,.2,.4],[.05,.3,.4]],TH)['F'],-1)
 def test_missing(self):
    with self.assertRaises(ValueError):predict([[.1,.5]],TH)
 def test_nan(self):
    with self.assertRaises(ValueError):predict([[.1,np.nan,.5],[.2,.2,.2]],TH)
 def test_unknown(self):self.assertEqual(counts([1,-1],[-1,-1])['false_accept'],1)
 def test_interpret(self):
    d=counts([0,1,-1],[0,0,0]);self.assertEqual((d['right'],d['wrong'],d['held']),(1,1,1))
 def test_threshold_edge(self):
    self.assertEqual(predict([[.2,.2,.4],[.5,.5,.4]],TH)['V'],0)
 def test_anchor_shuffle(self):
    a=np.array([[.1,.21,.3],[.5,.4,.3]]);self.assertEqual(predict(a,TH),predict(a[:,[2,1,0]],TH))

