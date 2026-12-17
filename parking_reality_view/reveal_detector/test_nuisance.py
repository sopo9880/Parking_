import unittest
import numpy as np
from nuisance import vary,KINDS,amounts


class Control(unittest.TestCase):
    def setUp(self):
        self.im=np.array([[[0,100,255],[10,128,200],[220,40,60]]],np.uint8)

    def test_copy(self):
        for k in KINDS:
            self.assertFalse(np.shares_memory(self.im,vary(self.im,k)))
        self.assertEqual(vary(self.im,'same').tolist(),self.im.tolist())

    def test_channels(self):
        self.assertEqual(vary(self.im,'bright')[0,0].tolist(),[0,130,255])
        self.assertEqual(vary(self.im,'dim')[0,0].tolist(),[0,70,179])

    def test_shade(self):
        self.assertEqual(vary(self.im,'shade')[0,1].tolist(),[5,64,100])
        self.assertEqual(vary(self.im,'shade')[0,2].tolist(),[220,40,60])

    def test_shift(self):
        self.assertEqual(vary(self.im,'shift').tolist(),[[[0,100,255]]*3])

    def test_units(self):
        a=dict(boxes=[[1,2,9,11],[20,25,30,40]],events=[[1,2,9,11],[20,25,30,40]],color=[0,0])
        s=amounts(a,a,dict(B=.3,C=.3))
        self.assertEqual((s['X'],s['X_frames'],s['C2'],s['T1']),(2,1,0,2))


if __name__=='__main__':
    unittest.main()
