import unittest
import numpy as np
from field_control import control,reversal,magnitude,contamination
from field_change import GRIDS,transitions,compare,HALVES,history
from storage import ROOT,read


class TestDiagnostic(unittest.TestCase):
    def test_disjoint_input_order(self):
        r=np.random.default_rng(1)
        x=r.normal(size=(431,8))
        a,b=control(x,x,r.permutation(8))
        self.assertEqual(b['correct_supported'],8)
        self.assertEqual(len(a),8)
        a,b=control(x,np.zeros_like(x),r.permutation(8))
        self.assertEqual(b['one'],8)
        self.assertEqual(b['found_at_one'],0)
        self.assertEqual(b['correct_supported'],0)

    def test_paired_direction(self):
        u=np.array([[1.,-.1],[0.,.8]])
        v=np.array([[.4,-.3],[0.,-.9]])
        one=magnitude(u,v)
        two=magnitude(-u,-v)
        self.assertTrue(np.allclose(reversal(one,two),[[.4,0],[0,.1]]))
        self.assertTrue(np.allclose(reversal(one,one),0))

    def test_exposure(self):
        x=np.zeros((930,10,1),np.uint8)
        x[18:,:,0]=1
        x[13,2,0]=1
        row=contamination({'A':x})
        self.assertEqual(len(row),1)
        self.assertEqual(row[0]['mismatch_before'],1)
        self.assertEqual(row[0]['mismatch_after'],0)
        self.assertTrue(row[0]['rise'])


def integer_recheck():
    """Confirm the 5 FPS eligibility and ranks survive using exact integer window sums."""
    _,states,proof=history()
    assert proof==read(ROOT/'field-change.json')['input']
    archive=read(ROOT/'changes-private.json')
    for mode,idx in GRIDS.items():
        integer={c:s.reshape(930,10,-1)[:,idx].sum(axis=1).astype(np.int64) for c,s in states.items()}
        for i,j,t,rows in archive[mode]:
            a,b=HALVES[t]
            x,y=[transitions(integer[c][a:b])/len(idx) for c in (i,j)]
            new=compare(x,y)
            assert [(r[0],r[1]) for r in rows]==[z[:2] for z in new]
            assert np.allclose(np.array(new),np.array(rows),rtol=0,atol=1.e-10)
    print('Integer window sums agree for all camera pairs, splits and sampling grids.')


if __name__=='__main__':
    integer_recheck()
