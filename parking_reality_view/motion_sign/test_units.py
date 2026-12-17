import unittest
import numpy as np
from units import canonical,transform
from audit import partition,cardinality
from measure import events,match


class UnitTests(unittest.TestCase):
    def test_insufficient_not_zero(self):
        t=np.repeat(np.arange(60),2)
        p=np.arange(len(t)*2).reshape(-1,2)
        self.assertEqual(canonical(t,p),(None,None))

    def test_empty(self):
        self.assertEqual(canonical(np.array([]),np.zeros((0,2))),(None,None))

    def test_duplicate_points(self):
        t=np.repeat(np.arange(50),40)
        p=np.tile([3.,5.],(len(t),1))
        self.assertEqual(canonical(t,p),(None,None))

    def test_no_future_leak(self):
        t=np.repeat(np.arange(80),9)
        p=np.random.default_rng(63).normal(size=(len(t),2))
        a,r=canonical(t,p)
        p[t>=50]+=1e3
        b,s=canonical(t,p)
        self.assertEqual(r,s)
        np.testing.assert_equal(a[t<50],b[t<50])

    def test_affine_units(self):
        t=np.repeat(np.arange(65),10)
        p=np.random.default_rng(4438).normal(size=(len(t),2))
        a,r=canonical(t,p)
        for k in (.5,2.,8.):
            b,s=canonical(t,p*k)
            self.assertEqual(s,r*k)
            np.testing.assert_equal(a,b)

    def test_synthetic_negative(self):
        t=np.repeat(np.arange(55),11)
        p=np.random.default_rng(801).normal(size=(len(t),2))
        a,r=canonical(t,p)
        b,s=canonical(t,p*np.array([1.,2.]))
        self.assertFalse(np.array_equal(a,b))

    def test_temporal_iou_cardinality(self):
        rng=np.random.default_rng(148)
        t=np.repeat(np.arange(100),4)
        car=np.tile(np.arange(4),100)
        for _ in range(80):
            a,b=rng.random((2,len(t)))<.75
            first=events(t,car,car,a)
            second=events(t,car,car,b)
            x=partition(t,car,car,a)
            y=partition(t,car,car,b)
            for num,den in ((3,10),(1,2)):
                self.assertEqual(len(match(first,second,num/den)[0]),cardinality(x,y,num,den))
