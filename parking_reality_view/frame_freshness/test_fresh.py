from fresh import source,change,alarms,fit,repr_frame
import unittest,numpy as np
class Test(unittest.TestCase):
    def test_source(self):self.assertEqual([source(i,'J') for i in range(12)],[0,1,2,3,3,3,3,3,3,9,10,11])
    def test_fault(self):self.assertRaises(ValueError,source,13,'L')
    def test_alarm(self):self.assertEqual(alarms([None,0,0,2,0,0],.5),[False,False,True,False,False,True])
    def test_identical(self):
        a=np.ones((48,64,3),np.uint8);t=repr_frame(a);self.assertEqual(change(a,a,t,t),{'B':0.,'D':0.,'R':0.})
    def test_global(self):
        a=np.ones((48,64,3),np.uint8);v=a+4;p=change(a,v,repr_frame(a),repr_frame(v));self.assertEqual(p,{'B':1.,'D':4.,'R':0.})
    def test_reset(self):self.assertFalse(alarms([None,0,0,6],.2)[-1])
if __name__=='__main__':unittest.main()
