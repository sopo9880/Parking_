from quota import *
import unittest
class T(unittest.TestCase):
 def test_black(self):self.assertEqual(features(np.zeros((2,2)),np.zeros((2,2))),(0,0))
 def test_constant(self):self.assertEqual(features(np.ones((2,2))*80,np.ones((2,2))*40),(40,0))
 def test_clip(self):self.assertLessEqual(features([[255,0,0,0]],[[0,0,0,0]])[1],48)
 def test_rank(self):self.assertEqual(rank(2,[1,2,2,3]),4)
 def test_init(self):
  tri=[0,1,2];r={0:[1,0],1:[2,1],2:[3,2]};old={0:[4,4],1:[2,2],2:[1,1]};x=choices(tri,[r]*4,old);self.assertEqual(x['Q'],[0,1,2,0]);self.assertEqual(x['Z'],[2,1,0,0]);self.assertEqual(x['D'][0],0)
 def test_quota(self):
  tri=[3,4,5];r={c:[c,c] for c in tri};x=choices(tri,[r]*121,r)
  for seq in x.values():self.assertEqual([seq.count(c) for c in tri],[41,40,40])
 def test_tied(self):
  tri=[3,4,5];r={c:[0,0] for c in tri};self.assertEqual(choices(tri,[r]*6,r)['B'],tri+tri)
 def test_one(self):
  r={0:[0,0],1:[1,1],2:[2,2]};self.assertEqual(choices([0,1,2],[r],r)['Z'],[0])
if __name__=='__main__':unittest.main()
