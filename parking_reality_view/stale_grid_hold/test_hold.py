import unittest,numpy as np
from policy import State,hold,grid,motion,grow
class Tests(unittest.TestCase):
    def test_area(self):
        m=hold(np.zeros((9,16),bool),np.arange(144));self.assertEqual(m.sum(),36);self.assertTrue(m[0].all())
    def test_rank(self):
        a=np.zeros((9,16));a[-1,-1]=9;self.assertTrue(hold(a,np.arange(144))[-1,-1])
    def test_grid(self):
        x=grid([[0,0,0,0],[160,90,160,90]],(90,160));self.assertEqual(x.sum(),2);self.assertEqual(x[-1,-1],1)
    def test_motion(self):
        a=np.zeros((288,360),np.uint8);self.assertTrue(np.all(motion(a,a)==0))
    def test_grow(self):
        a=np.zeros((9,16));a[3,4]=2;self.assertEqual((grow(a)>0).sum(),9)
    def test_unknown(self):
        a=np.zeros((288,360),np.uint8);r=State().step(a,np.zeros((9,16)),True,np.arange(144));self.assertEqual(sum(r[k].sum() for k in 'UDF'),108);self.assertEqual(r['Z'].sum(),144)
if __name__=='__main__':unittest.main()
