import unittest,base64,zlib
import numpy as np
from overlap import graph,select,overlap,unpack
from lmo_stats import quant
def packet(im):
 rr,cc=np.where(im)
 if not len(rr):return [0,0,0,0,'']
 x,y=int(cc.min()),int(rr.min());w,h=int(cc.max()+1-x),int(rr.max()+1-y);return [x,y,w,h,base64.b64encode(zlib.compress(np.packbits(im[y:y+h,x:x+w]).tobytes())).decode()]
class Local(unittest.TestCase):
 def test_empty(self):self.assertEqual(unpack(packet(np.zeros((7,9),bool)),(7,9)).shape,(0,0))
 def test_invalid(self):
    with self.assertRaises(ValueError):unpack([0,0,0,0,'bad'],(4,5))
 def test_outside(self):
    m=np.ones((2,2),bool);q=packet(m);q[0]=5
    with self.assertRaises(ValueError):unpack(q,(2,3))
 def test_identity(self):
    m=np.eye(7,dtype=bool);v=packet(m);self.assertEqual(overlap(v,m,v,m),7)
 def test_right_edge(self):
    a=np.zeros((5,8),bool);b=a.copy();a[1:3,:3]=1;b[1:3,3:5]=1;x,y=packet(a),packet(b);self.assertEqual(overlap(x,unpack(x,a.shape),y,unpack(y,b.shape)),0)
 def test_all_shifts(self):
    # 16 masks per source, four offset combinations = 1,024 local intersection identities.
    n=0
    for i in range(16):
       for j in range(16):
          for u,v in ((0,0),(0,1),(1,0),(1,1)):
             a=np.zeros((4,4),bool);b=a.copy();a[0:2,0:2]=np.array([(i>>k)&1 for k in range(4)]).reshape(2,2);b[v:v+2,u:u+2]=np.array([(j>>k)&1 for k in range(4)]).reshape(2,2);x,y=packet(a),packet(b);self.assertEqual(overlap(x,unpack(x,a.shape),y,unpack(y,b.shape)),int((a&b).sum()));n+=1
    self.assertEqual(n,1024)
 def test_border_inclusive(self):
    a=np.ones((1,10),bool);b=a.copy();b[0,7:]=0;x=[packet(a),packet(b)];r=graph([[0,0,10,1]]*2,x,(1,10),'P');self.assertTrue(r[0][0][-1])
 def test_equal_seventy(self):
    a=np.zeros((3,20),bool);b=a.copy();a[1,0:10]=True;b[1,3:13]=True;args=([[0,0,15,3]]*2,[packet(a),packet(b)],a.shape);g=graph(*args,'P')[0];self.assertEqual(g,graph(*args,'F')[0]);self.assertEqual(g[0][4:],(7,True))
 def test_empty_candidate(self):
    q=packet(np.ones((1,1),bool));b=[[0,0,1,1],[2,2,3,3]];self.assertEqual(graph(b,[q,q],(3,3),'P'),([],0))
 def test_chain(self):
    g=[(0,1,8,8,8,True),(1,2,8,8,8,True)];self.assertEqual(select(g,[0,1,2]),([0,2],[[1,0]]));self.assertEqual(select(g,[1,0,2]),([1],[[0,1],[2,1]]))
 def test_quant(self):self.assertEqual(quant({'10':1,'30':1},.5),.2)

