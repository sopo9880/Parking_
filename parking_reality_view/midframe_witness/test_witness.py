import random,unittest
import numpy as np
from witness import *
class Test(unittest.TestCase):
    def test_transient(self):
        s=[set(),{1},set(),{2},set()];q=tally(s,1);self.assertEqual(q['E'],[0,0,0]);self.assertEqual(q['N'],[2,2,1]);self.assertEqual(q['O'],[1,1,0])
    def test_return(self):
        s=[{1},set(),set(),set(),{1}];self.assertEqual(tally(s,2)['M'],[1,1,1])
    def test_order(self):
        self.assertEqual(transitions([set(),{1}],(0,1)),(1,0));self.assertEqual(transitions([{2},set()],(0,1)),(0,1))
    def test_random(self):
        r=random.Random(219)
        for _ in range(200):tally([{v for v in range(8) if r.randrange(2)} for i in range(5)],r.randint(1,3))
    def test_tie(self):
        x=np.zeros((24,32,3),np.uint8);self.assertEqual(choose([x]*5),2)
    def test_level(self):
        a=np.arange(24*32*3,dtype=np.uint16).reshape(24,32,3).astype(np.uint8)//3;self.assertTrue(np.array_equal(thumbnail(a),thumbnail(a+50)))
    def test_duplicate_external(self):
        r=[{'car_id':4,'bbox':[2,2,1,1]},{'car_id':4,'bbox':[100,100,2,2]}];self.assertIsNone(eligible(r,[0,0,10,10]));self.assertEqual(eligible(r[1:],[0,0,10,10]),set())
if __name__=='__main__':unittest.main()

