import itertools,unittest
import numpy as np
from allocate import COST,solver,reference_value,priority
class Frame(unittest.TestCase):
    def test_oracle(self):
        rng=np.random.default_rng(8239)
        for n in range(6):
            q=rng.integers(0,1000000,size=(n,3)).tolist()
            for cap in range(20*n,62*n+1,7):
                out=solver(q,cap)
                all_=([sum(row[j] for j,row in zip(x,q)) for x in itertools.product(range(3),repeat=n) if sum(COST[j] for j in x)<=cap])
                self.assertEqual(sum(r[j] for r,j in zip(q,out)),max(all_))
                self.assertEqual(reference_value(q,cap),max(all_))
    def test_ties(self):
        self.assertEqual(solver([[1,1,1]]*12,1200),[0]*12)
    def test_priorities(self):
        self.assertEqual(priority([2,4],82),[0,2])
        for n in range(1,20):
            for cap in range(20*n,60*n,5):
                for fair in (True,False):self.assertLessEqual(sum(COST[j] for j in priority(list(range(n)),cap,fair)),cap)
    def test_infeasible(self):
        with self.assertRaises(ValueError):solver([[1,2,3]],19)
if __name__=='__main__':unittest.main()
