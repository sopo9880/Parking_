import unittest
from policy import choose,replay,calc
class Route(unittest.TestCase):
 def test_init(self):self.assertEqual(replay([[0,9,3],[0,9,3],[0,9,3]],'U'),[0,1,2])
 def test_4th(self):self.assertEqual(choose(3,[1,1,1],[0,99,0],'U'),0)
 def test_mean(self):self.assertEqual(choose(4,[2,1,1],[6,2,0],'U'),0)
 def test_mean_not_total(self):self.assertEqual(choose(4,[2,1,1],[6,4,0],'U'),1)
 def test_rotate(self):self.assertEqual(replay([[0,100,0]]*12,'R'),[0,1,2]*4)
 def test_unplayed(self):
    s=[[j*3,2*j+1,(j%5)*18]for j in range(24)];a=replay(s,'U');b=[[u if i==k else 100999 for i,u in enumerate(v)]for v,k in zip(s,a)];self.assertEqual(replay(b,'U'),a)
 def test_no_future(self):
    z=[[j,j%7,12-j]for j in range(24)];self.assertEqual(replay(z,'D')[:12],replay(z[:12],'D'))
 def test_zero_gap(self):
    v=dict(n=3,gt=10,pred=8,t50=7,t75=6,ae=2,joint=0,complete=0);q=calc(dict(by={'1':{a:v for a in 'ORSDUQ'}}));self.assertIsNone(q['recovered']);self.assertFalse(q['criteria'][-1])
 def test_must_explore(self):
    with self.assertRaises(ValueError):choose(5,[5,0,0],[10,0,0],'U')

