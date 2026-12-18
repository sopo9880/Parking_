import unittest,numpy as np
from axis_field import *
class Tests(unittest.TestCase):
 def source(self,x):return ('d',np.array([[0.,0.]]),np.array([x]))
 def test_global(self):self.assertTrue(np.allclose(spatial([[5,6]],[self.source([1,0])])[0]['D'],[1,0]))
 def test_radius(self):self.assertEqual(spatial([[4,0]],[self.source([1,0])])[0]['days'],1);self.assertEqual(spatial([[4.1,0]],[self.source([1,0])])[0]['days'],0)
 def test_days(self):
    a=('a',np.zeros((20,2)),np.tile([1,0],(20,1)));b=('b',np.zeros((1,2)),np.array([[-1,0]]));s=spatial([[0,0]],[a,b])[0];self.assertLess(s['coherence'],1e-10);self.assertEqual(s['days'],2)
 def test_equalbudget(self):
    f=[{'days':d,'coherence':c} for d,c in [(2,.8),(1,.99),(2,.4)]];z=options(f,[.4,.3,.1]);self.assertEqual(z['T'],[0]);self.assertEqual(z['Q'],[2])
 def test_unseen(self):self.assertFalse(options([{'days':3,'coherence':1}],[.5])['T'])
 def test_no_image(self):
    s=spatial([[1000,0]],[self.source([0,1])])[0];self.assertEqual(s['days'],0);self.assertTrue(np.allclose(s['H'],[0,1]))
if __name__=='__main__':unittest.main()
