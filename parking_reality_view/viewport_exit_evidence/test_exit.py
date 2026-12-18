import unittest
import numpy as np
from exit import conditions,inside,rules,proposals,gold,label
def line(xs):return np.array([[v,.5]for v in xs],float)
class ViewExit(unittest.TestCase):
 def test_bounds(self):self.assertEqual(inside(line([0,1,1.001,np.nan])).tolist(),[True,True,False,False])
 def test_still(self):self.assertEqual(rules(line([.99]*4)),dict(N=True,B=True,P=False,G=False))
 def test_out(self):self.assertEqual(rules(line([.92,.945,.97,.995])),dict(N=True,B=True,P=True,G=True))
 def test_in(self):self.assertFalse(rules(line([1.04,1.03,1.02,1.01]))['P'])
 def test_short(self):
    with self.assertRaises(ValueError):rules(line([.1,.2,.3]))
 def test_four_two(self):
    y=line([.92,.945,.97,.995,np.nan,np.nan])[:,None,:];self.assertEqual(proposals(y),[(3,0,'NBPG')]);y[1]=np.nan;self.assertFalse(proposals(y))
 def test_positive(self):
    x=line([.8,.99,1.01,1.04])[:,None,:];self.assertEqual(gold(x),{(1,0)});self.assertEqual(label(x,1,0),'+')
 def test_mixed_or_ended(self):
    for vals in ([.99,1.01,.99],[.99,1.01,np.nan],[.99,np.nan,np.nan]):
       x=line(vals)[:,None,:];self.assertFalse(gold(x));self.assertEqual(label(x,0,0),'?')
 def test_indistinguishable(self):
    h=[.92,.945,.97,.995];o=line(h+[np.nan,np.nan])[:,None,:];self.assertEqual(len(proposals(o)),1)
    labels=[label(line(h+z)[:,None,:],3,0)for z in ([1.02,1.05],[.999,.998])];self.assertEqual(labels,['+','-'])
 def test_coupled(self):
    x=np.full((90,7,2),.5);assert np.array_equal(conditions(x,8,'base'),conditions(x,8,'edge'),equal_nan=True)
    self.assertTrue(np.array_equal(np.isfinite(conditions(x,8,'edge')),np.isfinite(conditions(x,8,'both'))))
