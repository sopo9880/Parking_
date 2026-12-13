import unittest
import numpy as np
from field_change import transitions, dual_sign, neighbors, compare, stats, GRIDS


class Changes(unittest.TestCase):
    def test_windows(self):
        v=np.array([0.]*20+[1.]*10+[0.]*10)[:,None]
        delta=transitions(v)
        self.assertEqual(delta.shape,(21,1))
        self.assertEqual(set(np.where(delta[:,0]==1.)[0]),{10})
        self.assertEqual(delta[-1,0],-1)
        self.assertEqual(stats(delta)['both_directions'],1)
        self.assertEqual(dual_sign(delta[:,0],delta[:,0]),{-1,1})
        self.assertFalse(dual_sign(delta[:,0],-delta[:,0]))

    def test_series(self):
        x=np.random.default_rng(450).normal(size=(431,10))
        z=np.column_stack([x[:,3],x[:,1],np.zeros(len(x))])
        ok={(i,j) for i,j,_,p in compare(x,z) if p<=.05}
        self.assertEqual(ok,{(3,0),(1,1)})
        self.assertEqual(compare(x,np.zeros((431,2))),[])
        self.assertEqual(compare(x,x[:,[3,3]]),[])
        self.assertFalse(any(p<=.05 for *_,p in compare(x,np.roll(z,107,axis=0))))

    def test_neighbors(self):
        x=np.array([[1.,-1.,1.],[0.,-1.,1.]])
        loc=np.array([[0.,0.,1.,1.],[.3,.3,.8,.8],[2.,2.,3.,3.]])
        self.assertEqual(neighbors(x,loc),dict(up=3,with_opposite_neighbor=1,intervals_with_opposite_neighbor=1))

    def test_overlap(self):
        self.assertEqual(set(GRIDS['five'])-set(GRIDS['two']),set(GRIDS['exclusive']))
        self.assertRaises(ValueError,transitions,np.ones((19,1)))
        self.assertEqual(stats(transitions(np.ones((450,2))))['nonzero'],0)


if __name__=='__main__':
    unittest.main()
