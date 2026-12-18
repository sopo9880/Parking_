from ledger import group
import unittest
a=(1,0);b=(2,0);c=(3,0);d=(2,1)
class T(unittest.TestCase):
 def test_empty(self):self.assertEqual(group([],[],[])[0]['L'],[])
 def test_single(self):self.assertEqual(group([a],[a],[])[0]['L'],[[a]])
 def test_join(self):self.assertEqual(group([a],[a,b],[(a,b)])[0]['L'],[[a,b]])
 def test_no_native_join(self):self.assertEqual(len(group([a,b],[a,b],[(a,b)])[0]['L']),2)
 def test_two_sources(self):self.assertEqual(group([b,c],[a,b,c],[(a,b),(a,c)])[1]['many'],1)
 def test_fanout(self):self.assertEqual(len(group([a],[a,b,d],[(a,b),(a,d)])[0]['L']),3)
 def test_triple(self):self.assertEqual(len(group([a],[a,b,c],[(a,b),(a,c)])[0]['L']),1)
 def test_clique(self):self.assertEqual(len(group([a],[a,b,c],[(a,b),(a,c)])[0]['G']),2)
 def test_forbidden(self):self.assertEqual(len(group([b],[b,d],[(b,d)])[0]['L']),2)
 def test_repro(self):self.assertEqual(group([a],[a,b,c],[(a,b),(a,c)]),group([a],[c,b,a],[(c,a),(b,a)]))
if __name__=='__main__':unittest.main()
