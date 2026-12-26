"""Tiny shape fixtures. These check determinism and guard conditions, not field accuracy."""
import unittest
from itertools import combinations
from records import np, vm, visible, strip_ids, CACHE, Lock, HW
from rules import decide, variants, separated
import geometry as g


def boxes(*seq):
    return dict(b=[[l,5,r,25,.8,2] for l,r in seq],
                m=[vm.pack(np.ones((20,r-l),np.uint8),(l,5)) for l,r in seq])


def run(a,x,h,se=None):
    src=dict(SN=boxes(*a),SE=boxes(*(se or [])),X=boxes(*x),H=boxes(*h))
    result=decide(src,(40,100))
    return result['idx'],result['pairs'],variants(src,result['idx'])


class Pairs(unittest.TestCase):
    def test_remove(self):
        q,b,v=run([(10,42),(11,42)],[(11,42)],[(11,42)])
        self.assertEqual(q['V'],[1])
        self.assertEqual(b[0][-2],'representative')
        self.assertEqual(len(v['A']['b']),2)

    def test_one_unavailable(self):
        q,b,_=run([(10,42),(11,42)],[(10,42)],[])
        self.assertEqual(q['V'],[0,1])
        self.assertEqual(b[0][-2],'unknown')

    def test_two_distinct(self):
        q,b,_=run([(10,42),(11,42)],[(10,42)],[(11,42)],[(10,26),(26,42)])
        self.assertEqual(q['V'],[0,1])
        self.assertEqual(q['M'],[0])
        self.assertEqual(b[0][-2],'two')

    def test_chain(self):
        q,b,_=run([(10,44),(11,42),(14,44)],[(10,42)],[(11,42)])
        self.assertEqual(q['V'],[0,1,2])
        self.assertTrue(all(row[-2]=='multiple' for row in b))

    def test_distinct_neighbors(self):
        q,b,_=run([(10,20),(20,32)],[],[(10,20),(20,32)])
        self.assertEqual(q['V'],q['A'])
        self.assertEqual(q['V'],q['S'])
        self.assertFalse(b)

    def test_empty(self):
        q,b,_=run([],[],[])
        self.assertFalse(any(q.values()))
        self.assertFalse(b)

    def test_duplicates_in_h(self):
        q,_,_=run([],[],[(0,12),(0,12)])
        for k in 'BUS':
            self.assertEqual(q[k],[0])

    def test_different_location(self):
        q,_,_=run([(4,24)],[],[(40,80)])
        self.assertEqual(q['B'],[0,1])
        self.assertEqual(q['U'],[0,1])
        self.assertEqual(q['S'],[0])

    def test_edge(self):
        q,_,_=run([(5,20)],[],[(65,100)])
        self.assertEqual(q['S'],[0,1])

    def test_occlusion(self):
        a,b=boxes((0,80)),boxes((0,80))
        a['m']=boxes((0,40))['m']
        b['m']=boxes((40,80))['m']
        q=decide(dict(SN=a,H=b,X=boxes(),SE=boxes()),(40,100))
        self.assertEqual(q['idx']['B'],[0])
        self.assertEqual(q['idx']['S'],[0,1])

    def test_union(self):
        a,b,c=(g.Patch(x,1,np.ones((10,20),np.uint8)) for x in (16,0,32))
        self.assertTrue(separated(a,[b]))
        self.assertTrue(separated(a,[c]))
        self.assertFalse(separated(a,[b,c]))

    def test_hidden(self):
        self.assertFalse(separated(g.Patch(0,0,np.empty((0,0),np.uint8)),[]))

    def test_strips(self):
        self.assertEqual(int((~visible(240)).sum()),50)

    def test_documented_order(self):
        q,b,_=run([(10,42),(10,42)],[(10,42)],[(10,42)])
        self.assertEqual(q['V'],[0])


if __name__=='__main__':
    unittest.main()
