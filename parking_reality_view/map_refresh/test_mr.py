import unittest
from wire import *
class Test(unittest.TestCase):
 def test_full(self):
    a=[i%3 for i in range(192)];b=packet(1200,chunks(a),None);self.assertEqual(len(b),53);self.assertEqual(list(decode(b)[1].values()),chunks(a));self.assertEqual(decode(b),crossdecode(b))
 def test_sparse(self):
    c=chunks([0,1,2]*64);b=packet(99,c,[1,4,7,8,23]);self.assertEqual(len(b),20);self.assertEqual(decode(b),crossdecode(b))
 def test_reject(self):
    b=packet(1,chunks([0]*192),[0,1,2,3,4]);bad=b[:8]+b[5:8]+b[11:];self.assertRaises(ValueError,decode,bad);self.assertRaises(ValueError,decode,b[:-1]);self.assertRaises(ValueError,decode,b[:6]+bytes([255,255])+b[8:])
 def test_ttl(self):
    s=list(simulate([[1]*192]*15,'toy','R','burst'));self.assertEqual(s[7][2][1],0);self.assertGreater(s[7][2][-1],s[5][2][-1]);self.assertEqual(s[14][0],14)
 def test_full_clean(self):
    seq=[[x%3]*192 for x in range(11)]
    for _,_,c in simulate(seq,'toy','F','clean'):self.assertEqual(c[4],192)
 def test_priority(self):
    c=chunks([0]*192);q=[(1,)*8 if i>17 else v for i,v in enumerate(c)];a=pick('M',24,c,q,list(range(24)));self.assertEqual(a,[0,1,18,19,20])
 def test_cyclic(self):
    c=chunks([0]*192);self.assertEqual(len(set(sum((pick('R',j,c,c,[0]*24) for j in range(5)),[]))),24)
if __name__=='__main__':unittest.main()

