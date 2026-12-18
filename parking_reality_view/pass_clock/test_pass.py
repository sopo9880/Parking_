import unittest
from calibrate import *
class Test(unittest.TestCase):
 def simple(self,df=0,dr=0,n=4):
    x=[];y=[]
    for d,dt in ((1,df),(-1,dr)):
        for j in range(n):
            x.append((j*300,-d,j*20.,(2.,0.)));y.append((j*300+10+dt,d,j*20.))
    return x,y
 def test_zero(self):self.assertEqual(fit(*self.simple(),4)[0],dict(Z=0,A=0,B=0,V=0))
 def test_offset(self):
    for n in (-10,10):self.assertEqual(fit(*stamp(*self.simple(),n),4)[0]['B'],n)
 def test_inverse(self):
    x,y=self.simple();self.assertEqual(stamp(*stamp(x,y,10),-10),(x,y))
 def test_no_evidence(self):self.assertIsNone(fit([],[],4)[0]['V'])
 def test_oneway(self):
    x,y=self.simple();h,_=fit(x[:4],y[:4],4);self.assertEqual(h['A'],0);self.assertIsNone(h['B'])
 def test_asymmetry_witness(self):
    # 3s A->B, 1s B->A, zero clock; same anonymous readings as symmetric 2s delays and +1s B clock
    a=self.simple(5,-5);b=stamp(*a,-5);self.assertTrue(all(y[0]-x[0]==10 for x,y in zip(*b)));self.assertEqual(a,stamp(*b,5));self.assertEqual(fit(*a,4)[0]['B'],5)
 def test_ambiguity(self):
    x=[(0,-1,0.,None),(5,-1,1.,None)];y=[(20,1,.5)];self.assertEqual(pairs(x,y),[])
if __name__=='__main__':unittest.main()

