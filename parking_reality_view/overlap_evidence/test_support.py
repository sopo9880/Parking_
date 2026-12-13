import unittest
import numpy as np
from support import descriptor, lookup, scopes


class Verify(unittest.TestCase):
    def test_similarity_requires_dates(self):
        p=np.array([1.,0])
        n=np.array([0.,1])
        d={1:[p],0:[n]}
        self.assertEqual(lookup({0:d,1:d},p,4),('insufficient',2,None))
        past={0:d,1:d,2:d,3:{1:[n]}}
        self.assertEqual(lookup(past,p,4),('aligned',3,.5))
        self.assertEqual(lookup(past,n,4),('opposed',3,-.5))
        self.assertEqual(lookup(past,n+p,4),('tie',3,0))
        with self.assertRaises(ValueError):lookup(past,n,3)

    def test_change_exposure(self):
        p=np.repeat(np.arange(20,dtype=np.uint8),20).reshape(20,20)
        a=descriptor(p,[0,0,1,1])
        b=descriptor(p+16,[0,0,1,1])
        self.assertTrue(np.allclose(a,b))
        self.assertAlmostEqual(float(a@b)/2,1,places=5)
        self.assertTrue(np.isfinite(descriptor(p*0,[0,0,1,1])).all())

    def test_times(self):
        self.assertEqual(scopes([1]),['any'])
        self.assertEqual(scopes([0,1]),['any','not_later','equal_minute'])
        self.assertEqual(scopes([0,-1]),['any','not_later','earlier','equal_minute'])
        self.assertEqual(scopes([-1]),['any','not_later','earlier'])
        with self.assertRaises(ValueError):scopes([])

    def test_crops_must_be_valid(self):
        with self.assertRaises(ValueError):descriptor(np.zeros((9,9),np.uint8),[0,.8,0,.2])


class Review(unittest.TestCase):
    def test_distinct(self):
        from support_score import collapsed
        entry=dict(id=1,state='aligned',truth='occupied')
        self.assertEqual(collapsed([entry,entry]),[entry])
        with self.assertRaises(ValueError):
            collapsed([entry,dict(entry,state='opposed')])

    def test_no_votes_is_not_a_pass(self):
        from support_score import score,gate
        v=score([dict(id=i,state='aligned' if i<2 else 'opposed',
                 truth='occupied' if i<2 else 'free') for i in range(3)])
        self.assertFalse(score([])['ratio_nonincreasing'])
        self.assertFalse(gate(v,[v]*5+[score([])]*3)['eligible_for_followup_only'])
        self.assertTrue(gate(v,[v]*6+[score([])]*2)['eligible_for_followup_only'])
