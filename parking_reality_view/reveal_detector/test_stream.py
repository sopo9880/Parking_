"""Check interleaving, resets and causal history with invented arrays."""
from unittest.mock import patch
import unittest
import numpy as np
from stream import Stream


def detector(x):
    return int(x[0,0,0]),np.array([[0.,0.,6.,6.]])


def diff(old,cur,model,cut):
    return [old[1],cur[1]]


@patch('stream.changes',diff)
class Cases(unittest.TestCase):
    def setUp(self):
        self.s=Stream(detector,None,{},12)
        self.im=np.ones((20,30,3),np.uint8)

    def test_first(self):
        r=self.s.feed('a',0,self.im)
        self.assertEqual(r['history'],'first')
        self.assertIsNone(r['estimated'])

    def test_interleaved(self):
        self.s.feed(1,0,self.im)
        self.s.feed(2,0,2*self.im)
        self.assertEqual(self.s.feed(1,12,3*self.im)['estimated'],[1,3])
        self.assertEqual(self.s.feed(2,8,7*self.im)['estimated'],[2,7])

    def test_reorder(self):
        self.s.feed(1,5,self.im)
        self.assertEqual(self.s.feed(1,4,self.im)['history'],'order')
        self.assertEqual(self.s.feed(1,6,self.im)['history'],'first')

    def test_shape(self):
        self.s.feed(1,0,self.im)
        self.assertEqual(self.s.feed(1,3,self.im[:16])['history'],'shape')
        self.assertEqual(self.s.feed(1,4,self.im[:16])['history'],'ok')

    def test_gap(self):
        self.s.feed(1,0,self.im)
        self.assertEqual(self.s.feed(1,12.01,self.im)['history'],'gap')
        self.assertEqual(self.s.feed(1,14,self.im)['history'],'ok')

    def test_controlled_reset(self):
        self.s.feed('a',0,self.im)
        self.s.feed('b',0,self.im)
        self.s.reset('a')
        self.assertEqual(self.s.feed('a',1,self.im)['history'],'first')
        self.assertEqual(self.s.feed('b',1,self.im)['history'],'ok')

    def test_buffer(self):
        self.s.feed('a',0,self.im)
        self.im[:]=0
        self.assertTrue(self.s.memory['a'][1].all())

    def test_format(self):
        with self.assertRaises(ValueError):
            self.s.feed('a',0,self.im.astype(float))


if __name__=='__main__':
    unittest.main()
