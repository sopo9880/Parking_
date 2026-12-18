import unittest,numpy as np
from tile import *
class Test(unittest.TestCase):
 def arr(self,n):return (bytes([n]),np.full((24,32),n,dtype=np.int16))
 def test_one(self):
    a=[self.arr(0)]*4;b=[self.arr(10)]*4;c=[self.arr(20),self.arr(0),self.arr(20),self.arr(20)];self.assertEqual(set(evaluate(a,b,c).values()),{1})
 def test_all(self):
    a=[self.arr(0)]*4;b=[self.arr(10)]*4;self.assertEqual(set(evaluate(a,b,a).values()),{-1})
 def test_static(self):
    a=[self.arr(10)]*4;self.assertEqual(set(evaluate(a,a,a).values()),{-1})
 def test_previous(self):
    a=[self.arr(0)]*4;b=[self.arr(10)]*4;self.assertEqual(set(evaluate(a,b,b).values()),{-1})
 def test_odd(self):
    a=np.zeros((17,19,3),np.uint8);self.assertEqual(sum(p.size for p in patches(a)),a.size)
 def test_jpeg(self):
    rng=np.random.default_rng(14);a=rng.integers(0,255,(48,64,3),dtype=np.uint8);self.assertNotEqual(descriptor(a)[0],descriptor(a,True)[0])
 def test_indistinguishable(self):
    a=np.zeros((40,56,3),np.uint8);o=cases([a,a.copy(),a.copy()],0);self.assertEqual(o['P'],o['U']);self.assertEqual(o['J'],o['Q'])
if __name__=='__main__':unittest.main()

