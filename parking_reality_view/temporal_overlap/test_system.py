"""Leakage, coordinate, candidate and control tests, with no dependency on field data."""
import json
import unittest
import numpy as np
import blind
import crop
import identity
from datasets import encode
from transfer import N, Transfer, holm
from diagnose import moved


class Diagnostics(unittest.TestCase):
    def test_identity_ties_and_absence(self):
        x=np.ones((2,2))
        self.assertFalse(identity.mutual(x,x).any())
        self.assertFalse(identity.mutual(-np.eye(3)-1,-np.eye(3)-1).any())
        self.assertEqual(identity.mutual(np.eye(3),np.eye(3)).sum(),3)
        np.testing.assert_array_equal(identity.mutual(np.array([[3],[2]]),np.array([[1,3]])),[[False],[True]])
        self.assertFalse(identity.mutual(np.eye(2),np.eye(2)[::-1]).any())
        with self.assertRaises(ValueError):
            encode([[1,.4,1337]])

    def test_no_identity_leakage(self):
        coords=[[.15,.75,89],[.3,.1,102]]
        random_ids=[[.15,.75,90],[.3,.1,77]]
        for u,v in zip(identity.feature_set(coords),identity.feature_set(random_ids)):
            np.testing.assert_array_equal(u,v)
        np.testing.assert_array_equal(identity.average(coords),identity.average(random_ids))
        point=encode([[0,0],[1,1],[.72,.65]])
        np.testing.assert_allclose(point.sum(1),1)
        self.assertEqual(point[1,-1],1)

    def test_window_exact(self):
        np.testing.assert_array_equal(blind.WINDOWS.sum(1),18)
        for j,win in enumerate(blind.WINDOWS):
            self.assertEqual(blind.rectangle(win,np.zeros(N))[0],j)
            x,y=crop.xy(j)
            self.assertTrue(0<=x<=864-288 and 0<=y<=486-146)
        self.assertEqual(len(blind.TICKS),2272)
        self.assertFalse(np.any(blind.TICKS%5==0))

    def test_motion(self):
        f=lambda x:[[x,10,x+100,50,.9,2]]
        boxes={0:[f(0)],6:[f(12)],10:[f(20)]}
        np.testing.assert_allclose(blind.motion(boxes,10,0,True),moved(f(0),f(20)))
        boxes[6]=[f(90)]
        self.assertEqual(len(blind.motion(boxes,10,0,True)),0)
        boxes[6]=[[]]
        self.assertEqual(len(blind.motion(boxes,10,0,True)),0)
        boxes[0]=[[]]
        self.assertEqual(len(blind.motion(boxes,10,0)),0)

    def test_recovery_matches_at_most_once(self):
        crop_result=np.array([[10,10,70,70,.75,2]])
        ref=np.vstack([crop_result,crop_result+np.array([[3,0,0,0,0,0]])])
        self.assertEqual(crop.links(ref,crop_result).sum(),1)
        self.assertEqual(crop.links(ref,np.zeros((0,6))).sum(),0)
        self.assertEqual(crop.links(np.zeros((0,6)),crop_result).sum(),0)

    def test_independent_prefix(self):
        rng=np.random.default_rng(56)
        fit=rng.uniform(size=(20,2,N))
        query=rng.uniform(size=(12,N))
        hist=rng.uniform(size=(50,N))
        previous={1:rng.uniform(size=(12,N))}
        expected=blind.predict(fit,query,hist,previous)[0][1]
        query[4:]=rng.uniform(size=(8,N))
        previous[1][4:]=0
        changed=blind.predict(fit,query,hist,previous)[0][1]
        np.testing.assert_array_equal(expected[:4],changed[:4])

    def test_multiple_testing(self):
        records=[dict(p=p,both=200,blocks=10,over_prior=.1,over_global=.12,over_rotated=.05,
                      min_leave_one_block=.01) for p in [.06,.002,.02]]
        holm(records)
        self.assertEqual([r['pass_direction'] for r in records],[False,True,True])


if __name__=='__main__':
    unittest.main()
