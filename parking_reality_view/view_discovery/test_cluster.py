import unittest,numpy as np
from cluster import *
class Tests(unittest.TestCase):
 def graph(self,n,edges):
    a=np.zeros((n,n),bool)
    for i,j in edges:a[i,j]=a[j,i]=True
    return a
 def test_three_chain(self):a=self.graph(3,[(0,1),(1,2)]);self.assertEqual(cc(links(a,False)),[0,0,0]);self.assertEqual(cc(links(a,True)),[-1,-1,-1])
 def test_triangle(self):a=self.graph(3,[(0,1),(1,2),(0,2)]);self.assertEqual(cc(links(a,True)),[0,0,0])
 def test_bridge(self):a=self.graph(6,[(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(2,3)]);self.assertEqual(cc(links(a,True)),[0,0,0,1,1,1]);self.assertEqual(len(set(cc(links(a,False)))),1)
 def test_rare(self):z=metrics([0,0,0,-1],[2,2,2,1],2);self.assertEqual((z['correct'],z['rare'],z['false'],z['covered']),(3,3,0,3))
 def test_false(self):z=metrics([0,0,0],[0,1,1],None);self.assertEqual((z['mixed'],z['correct'],z['false']),(1,1,2))
 def test_medoids(self):a=np.array([0,1,50,51,90,91]);self.assertEqual(len(set(medoids(np.abs(a[:,None]-a)))),3)
if __name__=='__main__':unittest.main()

