import unittest,itertools,random
from bounds import *
class T(unittest.TestCase):
 def test_peak_tie(self):self.assertEqual(peak([(0,1,0,5),(1,2,5,10)]),2)
 def test_sequential(self):
    z,g=narrow([(0,1,0,3),(1,2,4,6)],{1:[0]});self.assertEqual(z,dict(B=1,T=1,F=1,P=1))
 def test_overlap(self):
    z,g=narrow([(0,1,0,3),(1,2,2,6)],{1:[0]});self.assertEqual(z['B'],1);self.assertEqual(z['T'],2)
 def test_limit(self):
    z,g=narrow([(0,1,0,3),(1,2,185,200)],{1:[0]});self.assertEqual(z['F'],2);self.assertEqual(z['P'],1)
 def test_noportal(self):
    z,g=narrow([(0,1,0,3),(1,2,5,9)],{});self.assertEqual(z['T'],1);self.assertEqual(z['P'],2)
 def test_same(self):
    z,g=narrow([(0,1,0,3),(1,1,9,20)],{});self.assertEqual(z['P'],1)
 def test_empty(self):self.assertEqual(narrow([],{})[0],{a:0 for a in 'BTFP'})
 def test_true(self):
    rr=[(0,1,9,14),(1,2,4,5),(2,2,19,22)];self.assertEqual(true_edges(rr,{0:'a',1:'a',2:'a'}),{(1,0),(0,2)})
 def test_uncovered_id(self):
    rr=[(0,1,0,1),(1,2,3,4),(2,3,3,4)];z,g=narrow(rr,{2:[0]});y={0:'A',1:'A',2:'B'};self.assertEqual(z['P'],len(set(y.values())));self.assertNotEqual(true_edges(rr,y)-g['P'],set())
 def test_exact_brute(self):
    rng=random.Random(541)
    for n in range(1,6):
       for k in range(24):
          es={(i,j)for i in range(n)for j in range(i+1,n)if rng.random()<.5};best=0
          for a in itertools.chain.from_iterable(itertools.combinations(es,r)for r in range(len(es)+1)):
             if len(set(x for x,y in a))==len(a)==len(set(y for x,y in a)):best=max(best,len(a))
          self.assertEqual(altmatching(n,es),best)
 def test_choice_not_forced(self):
    rr=[(0,1,0,1),(1,2,3,4),(2,3,7,9)];z,_=narrow(rr,{1:[0],2:[1]});self.assertEqual(z['P'],1);self.assertEqual(len(rr),3)
if __name__=='__main__':unittest.main()
