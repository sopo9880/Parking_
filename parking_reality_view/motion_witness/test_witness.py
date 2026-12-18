import unittest,numpy as np
from witness import *
class Tests(unittest.TestCase):
 def test_still(self):x=np.zeros((1,11,2));self.assertFalse(any(r[0] for r in measure(x,.03)[0].values()))
 def test_circle(self):x=disk(10000,np.random.default_rng(1));self.assertLessEqual(float(np.linalg.norm(x,axis=1).max()),.03)
 def test_slow(self):x=np.c_[np.arange(11)*.01,np.zeros(11)];y=x+disk(11,np.random.default_rng(2));self.assertFalse(measure(y[None],.03)[0]['P'][0])
 def test_excursion(self):x=np.c_[np.minimum(np.arange(11),10-np.arange(11))*.04,np.zeros(11)];r=measure(x[None],.03)[0];self.assertFalse(r['E'][0]);self.assertTrue(r['H'][0] and r['P'][0])
 def test_contract_break(self):x=np.zeros((11,2));x[3,0]=.15;self.assertTrue(independent(x,.03)['P'])
 def test_hole(self):x=np.zeros((31,2));x[16]=np.nan;self.assertEqual(windows(x)[:,0].tolist(),[0,20])
if __name__=='__main__':unittest.main()

