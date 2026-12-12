import unittest
import numpy as np
from field import masked
from transfer import (Transfer, N, evaluate, grid_change, holm, mass_maps, normalize, top)


class Test(unittest.TestCase):
    def test_pixels(self):
        f=np.full((122,216),123,dtype=np.uint8)
        np.testing.assert_array_equal(grid_change(f,f+40),np.zeros(N))
        m=masked(f.shape,[[432,243,864,486,1,2]])
        self.assertEqual(int(m.sum()),108*61)
        now=f.copy()
        now[:10,:10]=240
        a,b=grid_change(f,now,m)
        self.assertEqual(b.sum(),0)
        self.assertGreater(a.sum(),0)

    def test_future_independence(self):
        rng=np.random.default_rng(8)
        a=normalize(rng.uniform(size=(30,N)))
        s=rng.uniform(size=30)
        transfer=Transfer.fit(a[:20],a[:20,::-1],s[:20])
        old=transfer.predict(a[20:23],s[20:23])
        a[23:]=0
        current=transfer.predict(a[20:],s[20:])
        for k in old:np.testing.assert_allclose(old[k],current[k][:3])

    def test_absence_and_ties(self):
        x=np.zeros((40,N))
        self.assertIsNone(Transfer.fit(x,x,x[:,0]))
        self.assertEqual(evaluate(None,x,x,x[:,0])['both'],0)
        np.testing.assert_array_equal(top(x).sum(1),np.full(40,18))
        self.assertEqual(mass_maps(x)[0].sum(),0)

    def test_timing_and_null(self):
        rng=np.random.default_rng(502)
        r=np.eye(N)
        a=r[rng.integers(N,size=2000)]
        b=a[:,::-1]
        s=rng.random(len(a))
        p=Transfer.fit(a[:1000],b[:1000],s[:1000]).predict(a[1000:],s[1000:])
        blocks=np.arange(1000)//40
        matched=evaluate(p,a[1000:],b[1000:],blocks)
        independent=evaluate(p,a[1000:],b[:1000],blocks)
        # Same activity level in each view, independent changed location.
        holm([matched,independent])
        self.assertTrue(matched['pass_direction'])
        self.assertFalse(independent['pass_direction'])

    def test_intensity_only(self):
        rng=np.random.default_rng(351)
        level=np.tile(np.arange(3),500)
        x=np.eye(N)[level*60+rng.integers(60,size=len(level))]
        y=np.eye(N)[level*60+rng.integers(60,size=len(level))]
        strength=level+rng.random(len(level))*.1
        pred=Transfer.fit(x[:900],y[:900],strength[:900]).predict(x[900:],strength[900:])
        stat=evaluate(pred,x[900:],y[900:],np.arange(600)//40)
        holm([stat])
        self.assertFalse(stat['pass_direction'])

if __name__=='__main__':unittest.main()
