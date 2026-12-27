"""Small deterministic geometry checks. No labels or cctv frames needed."""
import unittest
from correspond import np,g,Pair,Witness,combined,exclusive,slide,match_one,pooled,TIME
from extract import contextual


def rect(x,w=12,y=0,h=12):
    return g.Patch(x,y,np.ones((h,w),np.uint8))


class DisjointTests(unittest.TestCase):
    def test_overlap(self):
        p,q=rect(0),rect(4)
        v=combined(p,q)
        self.assertEqual((v.area,v.w),(16*12,16))
        self.assertEqual(exclusive(p,q).area,20)
        self.assertEqual(exclusive(q,p).area,20)
        self.assertEqual(v.area,combined(q,p).area)
        self.assertEqual(p.area,int(p.p.sum()))

    def test_equal(self):
        p=rect(2)
        self.assertEqual(exclusive(p,p).area,0)
        self.assertEqual(combined(p,p).area,p.area)

    def test_clone_can_pass_old_rule(self):
        p=rect(0)
        v=Pair(p,p).judge(Witness.make([rect(0,6),rect(6,6)]))
        self.assertTrue(v['dual'] and v['clone'])
        self.assertFalse(v['distinct'] or v['prefer'])

    def test_different_targets(self):
        p,q=rect(0),rect(12)
        a=Pair(p,q)
        for w in ([p,q],[q,p]):
            v=a.judge(Witness.make(w))
            self.assertTrue(v['dual'] and v['prefer'] and v['distinct'])
            self.assertFalse(v['single'] or v['clone'])

    def test_one(self):
        p,q=rect(0),rect(2)
        v=Pair(p,q).judge(Witness.make([rect(1)]))
        self.assertTrue(v['single'])
        self.assertFalse(v['dual'] or v['distinct'])

    def test_unavailable(self):
        self.assertFalse(any(Pair(rect(0),rect(9)).judge(Witness.make([])).values()))
        self.assertFalse(match_one(rect(0),Witness.make([])))

    def test_overlap_witnesses(self):
        p,q=rect(0),rect(4)
        self.assertFalse(Pair(p,q).judge(Witness.make([p,q]))['dual'])

    def test_hollow(self):
        p=rect(0,16)
        q=rect(2,16)
        v=Pair(p,q).judge(Witness.make([rect(0,9),rect(9,9)]))
        self.assertTrue(v['dual'] and v['prefer'])
        self.assertFalse(v['distinct'])

    def test_pixels(self):
        a=rect(0,15)
        a.p[2:8,3:7]=0
        a=g.Patch(a.x,a.y,a.p)
        b=rect(5,7,3,6)
        self.assertEqual(combined(a,b).area,a.area+10)
        self.assertEqual(exclusive(a,b).area,np.count_nonzero(exclusive(a,b).p))

    def test_time(self):
        def flag(m):
            return {k:{'dual':c=='1'}for k,c in zip('xy',m)}
        self.assertFalse(slide([flag(i)for i in ('01','10','01','00')])['dual'])
        self.assertTrue(slide([flag(i)for i in ('01','00','01','11')])['dual'])
        self.assertTrue(pooled(flag('01').values())['dual'])

    def test_no_future_leak(self):
        def packet(j):
            return dict(y={'dual':j>0})
        r=contextual(lambda v:v,packet(0),packet,None)
        self.assertFalse(r['present']['dual'] or r['before']['dual'] or r['distant_before']['dual'])
        self.assertTrue(r['after']['dual'] and r['distant_after']['dual'])

    def test_endpoints(self):
        def packet(j):
            return dict(h={'aux':True}) if j>=0 else None
        z=contextual(lambda v:v,packet(0),packet,None)
        self.assertNotIn('before',z)
        self.assertNotIn('distant_before',z)
        self.assertIn('after',z)
        self.assertEqual({max(map(abs,s))for s in TIME.values()},{4,123})


if __name__=='__main__':
    unittest.main()
