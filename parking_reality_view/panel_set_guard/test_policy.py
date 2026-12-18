import unittest
from policy import pick,stat
class Tests(unittest.TestCase):
 def pack(self,v):return [(x,[3,2,1]) for x in v]
 def test_complete(self):p=pick(self.pack([1,2,0]));self.assertEqual(p['G'],[1,2,0])
 def test_hole(self):p=pick(self.pack([2,-1,1]));self.assertEqual(p['G'],[2,-1,1]);self.assertEqual(p['E'],[2,0,1])
 def test_duplicate(self):p=pick(self.pack([1,1,2]));self.assertEqual(p['G'],[-1,-1,2]);self.assertEqual(p['E'],p['G'])
 def test_all_blank(self):p=pick(self.pack([-1,-1,-1]));self.assertEqual(p['G'],[-1]*3);self.assertEqual(len(set(p['F'])),3)
 def test_false_fill(self):r=stat([2,0,1],[2,-1,1],1);self.assertEqual([r[k] for k in ('wrong','outside','absent','unique')],[1,1,1,2])
 def test_duplicate_not_false_label(self):r=stat([0,0,1],[0,0,1],0);self.assertEqual((r['wrong'],r['double'],r['alltrue'],r['all3']),(0,1,1,0))
if __name__=='__main__':unittest.main()

