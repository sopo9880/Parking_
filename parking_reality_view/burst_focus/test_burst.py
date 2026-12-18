import unittest,numpy as np
from burst import *
class TestBurst(unittest.TestCase):
 def setUp(self):self.x=np.random.default_rng(2).integers(0,256,(112,154),np.uint8)
 def test_equal(self):d,n=predict(self.x,self.x,True);self.assertTrue(np.array_equal(d['S'],d['C']) and np.array_equal(d['C'],d['A']))
 def test_symmetry(self):a,b=pairs(self.x,1,4)['I'];x,n=predict(a,b,True);y,m=predict(b,a);self.assertEqual(n,m);self.assertTrue(np.array_equal(x['C'],y['C']))
 def test_repeat(self):v=pairs(self.x,0,1);self.assertTrue(np.array_equal(*v['F']));self.assertFalse(np.array_equal(*v['I']))
 def test_zero(self):d,n=predict(self.x*0,self.x*0,True);self.assertTrue(all(n));self.assertFalse(any(q.any() for q in d.values()))
 def test_edge(self):self.assertEqual(alerts([1,4,8,1]).tolist(),[True,False,False,True]);self.assertFalse(alerts([.65,1,1,.65]).any())
 def test_ref(self):self.assertTrue(all(np.array_equal(x,y) for x,y in zip(terms(self.x),ref(self.x))))
 def test_shape(self):
    with self.assertRaises(ValueError):predict(self.x,self.x[:-1])
if __name__=='__main__':unittest.main()

