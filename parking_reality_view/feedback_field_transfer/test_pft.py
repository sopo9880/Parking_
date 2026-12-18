import itertools,unittest
from pft_stats import at,join,calc
class Transfer(unittest.TestCase):
 def test_tie(self):self.assertEqual(at(2,[0]*3,[2]*3,[1]*3),2)
 def test_ignore_nonselected(self):self.assertEqual(join([2,3,4],[8,9,10],1),[2,9,4])
 def test_raw(self):self.assertEqual(join([2,3,4],[8,9,10],-1),[2,3,4])
 def test_oracle(self):
    y=[1,0,2]
    for lo in itertools.product(range(3),repeat=3):
       for hi in itertools.product(range(3),repeat=3):
          err=lambda j:sum(abs(t-v)for t,v in zip(y,join(lo,hi,j)));self.assertEqual(err(at(0,y,lo,hi)),min(err(j)for j in range(3)))
 def test_lists(self):self.assertEqual(join([[],[[1]],[]],[[[3]],[],[[4]]],0),[[[3]],[[1]],[]])
 def test_gates(self):
    v={a:dict(ae=20,joint=1,positions={'12':2,'20':3},false_change=10)for a in 'ORSDUQ'};v['Q']['ae']=16;v['U']['ae']=18;q=calc(dict(methods=v));self.assertEqual(q['recovered'],.5);self.assertFalse(q['criteria'][3])
 def test_no_room(self):
    v={a:dict(ae=20,joint=1,positions={'12':2,'20':3},false_change=10)for a in 'ORSDUQ'};self.assertIsNone(calc(dict(methods=v))['recovered'])

