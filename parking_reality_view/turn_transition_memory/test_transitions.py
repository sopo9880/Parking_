import unittest
from transition import *
def path(cells):
 return np.array([[6*x+1,6*y+1]for x,y,n in cells for _ in range(n)],float)
class Traffic(unittest.TestCase):
 def test_straight(self):
    e,n=events(path([(0,0,3),(1,0,3),(2,0,3)]),0);self.assertEqual(e,[((1,0),DIRS.index((1,0)),DIRS.index((1,0)))]);self.assertEqual(n,1)
 def test_turn(self):
    e,n=events(path([(0,0,3),(1,0,3),(1,1,3)]),0);self.assertEqual(DIRS[e[0][2]],(0,1))
 def test_short(self):self.assertEqual(events(path([(0,0,3),(1,0,2),(0,0,4)]),0),([],0))
 def test_jump(self):self.assertFalse(events(path([(0,0,3),(1,0,3),(4,0,3)]),0)[0])
 def test_nan(self):
    a=path([(0,0,3),(1,0,3),(2,0,3)]);a[5]=np.nan;self.assertFalse(events(a,0)[0])
 def test_diagonal(self):
    e,_=events(path([(0,0,3),(1,1,3),(2,2,3)]),0);self.assertEqual(e[0][1:],(DIRS.index((1,1)),)*2)
 def test_anonymous(self):
    f=fitted([]);v=probs(f,f,(5,6),2);self.assertTrue(np.array_equal(v['G'],v['T']))
 def test_normalization(self):
    e=[((1,2),1,3)]*10;f=fitted(e);z=probs(f,f,(1,2),1);self.assertTrue(all(np.isclose(np.sum(v),1)and np.min(v)>0 for v in z.values()))
 def test_control(self):
    e=[((1,2),i%3,i%5)for i in range(24)];f=fitted(e);g=fitted(e,True);self.assertTrue(np.array_equal(f[1][(1,2)],g[1][(1,2)]));self.assertEqual(sum(v.sum()for v in g[0].values()),24)
 def test_unsupported(self):
    f=fitted([((1,2),1,3)]);q=metrics([((1,2),1,5)],f,f);self.assertEqual(q['unseen_turn_among_known'],1);self.assertEqual(q['seen_cell_in'],1)
 def test_heldout_cell(self):
    f=fitted([]);q=metrics([((10,20),6,3)],f,f);self.assertEqual(q['unseen_transition'],1);self.assertEqual(q['seen_cell_in'],0)

