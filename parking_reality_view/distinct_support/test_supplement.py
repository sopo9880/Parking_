"""Selection and one-to-one tests with wholly artificial binary arrays."""
import base64
import zlib
from collections import Counter
import unittest
from extend import exchange
from score_extended import update,check_ties
import numpy as np

HW=(128,256)


def pack(regions):
    result=dict(b=[],m=[])
    for x,y,w,h in regions:
        pixels=np.packbits(np.ones(w*h,np.uint8))
        s=base64.b64encode(zlib.compress(pixels.tobytes())).decode('ascii')
        result['m'].append([x,y,w,h,s])
        result['b'].append([x,y,x+w,y+h,0.80,2])
    return result


def run(old,candidates,witness):
    ids=list(range(len(old)))
    p=dict(SN=pack(old),H=pack(candidates))
    d=dict(idx=dict(V=ids,S=ids+list(range(len(old),len(old)+len(candidates)))))
    t=pack(witness)
    result=exchange(p,d,t,HW)
    check_ties(p,d,t,HW,result)
    return result


class ExtraTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(run([],[],[]),[])
        self.assertEqual(run([],[(8,8,5,5)],[]),[dict(i=0,direct=None,separate=None)])

    def test_junction(self):
        # The enlarged auxiliary mask covers a quarter of the previous instance.
        r,=run([(8,8,4,4)],[(12,8,4,4)],[(11,8,5,4)])
        self.assertEqual(r['direct'],0)
        self.assertIsNone(r['separate'])

    def test_own(self):
        x=(80,62,5,5)
        r,=run([(15,13,18,19)],[x],[x])
        self.assertEqual(r['direct'],0)
        self.assertEqual(r['separate'],0)

    def test_competing(self):
        r=run([],[(8,8,4,4),(12,8,4,4)],[(8,8,8,4)])
        for k in ('direct','separate'):
            self.assertEqual(sum(v[k] is not None for v in r),1)

    def test_cue_required(self):
        x=(60,60,84,62)
        r,=run([],[x],[x])
        self.assertEqual(r['direct'],0)
        self.assertIsNone(r['separate'])

    def test_explicit_denominator(self):
        c=Counter()
        update(c,dict(direct=0,separate=None))
        update(c,dict(direct=None,separate=0))
        self.assertEqual((c['n'],c['direct'],c['separate'],c['direct_only'],c['separate_only']),(2,1,1,1,1))
        self.assertNotIn('before_n',c)


if __name__=='__main__':
    unittest.main()
