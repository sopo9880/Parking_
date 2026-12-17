"""Both witnesses, geometry preservation and independent pair scoring on invented examples."""
import unittest
import numpy as np
from exchange import decision,eval_pair,trial,exchange_truth,check_ci

A=[1,1,11,11]
B=[25,1,35,11]
C=[45,1,55,11]
Z=[0,0,60,12]


def pair(old,new,a,b):
    def row(boxes,events):
        return dict(boxes=boxes,events=events,color=[.30 for _ in boxes])
    return decision(row(old,a),row(new,b),dict(B=.30,C=.30))


class Cases(unittest.TestCase):
    def test_empty(self):
        p=pair([],[],[],[])
        self.assertEqual(p['swap']['X'],[])
        self.assertEqual(p['out']['X'],[])

    def test_unpaired(self):
        p=pair([A],[B],[],[])
        self.assertEqual(p['out']['X'],[A])
        self.assertEqual(p['in']['X'],[B])
        self.assertEqual(p['swap']['X'],[])

    def test_one_way(self):
        p=pair([A],[A],[],[A])
        self.assertEqual(p['swap']['X'],[])
        self.assertEqual(p['in']['Y'],[A])
        self.assertEqual(p['swap']['T1'],[A+A])
        self.assertEqual(p['swap']['C2'],[A+A])

    def test_crossed(self):
        p=pair([A,B],[B,A],[A],[B])
        self.assertEqual(p['swap']['X'],[])

    def test_both(self):
        p=pair([A,B],[C,A],[A],[A])
        self.assertEqual(p['swap']['X'],[A+A])
        self.assertEqual(p['in']['X'],[C,A])
        self.assertEqual(p['out']['X'],[A,B])

    def test_near_is_not_snapped(self):
        p=pair([A],[A],[A],[[1,1,11,10.9]])
        self.assertEqual(p['swap']['X'],[])

    def test_both_ends(self):
        gt=exchange_truth(np.asarray([A,A]),np.asarray([A]))
        self.assertEqual(gt.shape,(1,8))
        self.assertEqual(eval_pair([A+B,B+A],gt,Z,Z)['hit'],0)
        self.assertEqual(eval_pair([A+A,A+A],gt,Z,Z)['hit'],1)

    def test_id(self):
        def gt(ids):
            return dict(cars=[[1,1,10,10,i,100] for i in ids],zone=Z)
        p=pair([A],[A],[A],[A])
        self.assertEqual(trial(p,gt([1]),gt([2]))['swap']['X']['hit'],1)
        self.assertEqual(trial(p,gt([1]),gt([1]))['swap']['X']['hit'],0)
        self.assertIsNone(trial(p,gt([1,1]),gt([2])))

    def test_blocks(self):
        a=dict(gt=1,pred=1,hit=1)
        b=dict(gt=1,pred=1,hit=0)
        c=check_ci([dict(X=a,C2=b)]*3)
        self.assertEqual((c['lower'],c['upper']),(1.,1.))


if __name__=='__main__':
    unittest.main()
