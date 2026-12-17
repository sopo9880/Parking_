"""Review adapter invariants on generated arrays. No weights or recordings."""
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
from review_pair import local_pair, review

A = [4,4,14,14]
B = [26,26,40,40]
FRAME = np.zeros((44,44,3), np.uint8)
CUT = {'P':.30}


def response(index, score):
    return [index, .9, .9, score]


def read(a, b, old=(), now=(), gap=1):
    with patch('review_pair.compare', return_value={'old':list(old),'now':list(now)}):
        return review(FRAME, FRAME, a, b, gap, {}, CUT)


class AdapterTest(TestCase):
    def test_empty(self):
        out = read([],[])
        self.assertEqual(out['now'],dict(observed=[],review=[]))
        self.assertEqual(out['old'],out['now'])

    def test_two_way(self):
        out = read([A,B],[B,A])
        for info in out.values():
            self.assertEqual(info['review'],[dict(counterpart='geometry_only', peer=i) for i in (1,0)])

    def test_support_is_not_observation(self):
        out = read([A],[],[response(0,.30)])
        self.assertEqual(out['old']['review'],[dict(counterpart='estimated_support')])
        self.assertEqual(out['now']['observed'],[])

    def test_unknowns(self):
        out = read([],[A,A],[],[response(0,.29)])
        self.assertEqual(out['now']['review'],[dict(counterpart='unknown', queried=x)
                                                for x in (True,False)])
        self.assertEqual(out['now']['observed'],[A,A])

    def test_age(self):
        for sec in (-1,0,1861,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                read([],[],gap=sec)
        self.assertIn('now',read([],[],gap=1860))

    def test_reject_before_prediction(self):
        for bad in (FRAME[:10],FRAME[:,:,0],FRAME.astype(float)):
            with self.assertRaises(ValueError):
                local_pair(FRAME,bad,1,(None,{},CUT))

    def test_bounds(self):
        for box in ([0,0,22,45],[-1,0,1,3],[3,3,7,3]):
            with self.assertRaises(ValueError):
                read([box],[])

    def test_pair_preserves_order(self):
        outputs = iter([np.array([A,B]),np.array([A])])
        events = []
        def seen(im):
            events.append(int(im.max()))
            return 0,next(outputs)
        with patch('review_pair.compare',return_value={'old':[response(1,.6)],'now':[]}):
            out = local_pair(FRAME,FRAME+1,10,(seen,{},CUT))
        self.assertEqual(events,[0,1])
        self.assertEqual(out['old']['observed'],[A,B])
        self.assertEqual(out['now']['observed'],[A])
        self.assertEqual(out['old']['review'][1],dict(counterpart='estimated_support'))


if __name__ == '__main__':
    main()
