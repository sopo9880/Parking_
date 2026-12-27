"""Temporal denominators, labels and concentration safeguards."""
import unittest
from collections import Counter
from test_dsa import rect
from measure_dsa import common,regular,location,target,np


class Coverage(unittest.TestCase):
    def test_partial_schedule(self):
        c=Counter()
        r=dict(flags=1,present=dict(aux=True,self=True))
        common(c,r,True)
        self.assertNotIn('independent_n',c)
        self.assertEqual(c['present_n'],1)
        common(c,dict(r,independent=dict(aux=False,self=False)),True)
        self.assertEqual((c['present_n'],c['aux_at_independent'],c['independent_n'],c['independent_aux']),(2,1,1,0))

    def test_both_periods_required(self):
        c=Counter()
        r={'before':dict(self=False,aux=True)}
        regular(c,r,True)
        self.assertEqual(c['common_before'],0)
        r['distant_before']=dict(self=False,aux=False)
        regular(c,r,True)
        self.assertEqual(c['common_before'],1)
        self.assertEqual(c['before_aux_near_only'],1)

    def test_shared_and_separate(self):
        b=np.eye(2)
        m=np.array([[1,0],[1,0]])
        self.assertEqual(target(b,m,0,1),'two')
        self.assertEqual(target(m,m,0,1),'shared')
        self.assertEqual(target(m,np.zeros_like(m),0,1),'other')

    def test_not_transitive(self):
        z=location([rect(i) for i in (0,4,8,12)])
        self.assertEqual(z,dict(max_at_one=3,isolated=0,empty=0))

    def test_empty(self):
        self.assertEqual(location([])['max_at_one'],0)
        self.assertEqual(location([rect(0,0)])['empty'],1)


if __name__=='__main__':
    unittest.main()
