import unittest
from batch_core import select,order
def make():
    rows=[]
    for g in ('2','train','validation'):
        for i in range(40):
            rows.append(dict(source='cnr' if g=='2' else 'ndis',key=g+'/image/'+str(i),pixel=f'{(i*31)%101:03}'+g))
    return rows
class TB(unittest.TestCase):
    def test_count(self):
        groups=select(make());self.assertEqual(len(groups),60);self.assertEqual(sum(t=='mix' for t,_,_ in groups),30)
    def test_same_selection(self):
        s=select(make());a={j for t,_,li in s if t=='hom' for j in li};b={j for t,_,li in s if t=='mix' for j in li};self.assertEqual(len(a),90);self.assertEqual(a,b)
    def test_types(self):
        rows=make();s=select(rows)
        for t,_,ids in s:self.assertEqual(len({rows[j]['key'].split('/')[0] for j in ids}),3 if t=='mix' else 1)
    def test_no_input_change(self):
        rows=make();prev=[r.copy() for r in rows];select(rows);self.assertEqual(rows,prev)
    def test_order(self):
        for i in range(8):
            for r in range(3):self.assertEqual(set(order(i,r)),set('SQBA'))
        self.assertEqual(len({order(0,r) for r in range(4)}),4)
    def test_reject_short(self):
        with self.assertRaises(AssertionError):select(make()[:11])
if __name__=='__main__':unittest.main()

