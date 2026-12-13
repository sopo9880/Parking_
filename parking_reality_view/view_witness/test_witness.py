import unittest
from witness import compare_local, adjacency, observe_three, xy, decide

P = [[.2,.1,.4,.6],[.65,.22,.88,.90]]
Q = [[.22,.12,.42,.63]]
V = [2,4,7]
L = [((2,0),(4,0))]
T = {2:30,4:31,7:31}
H = {c:[1,2] for c in V}
REF = {c:P for c in V}


def run(main,alt,link=L,t=T):
    return observe_three(REF,link,dict(zip(V,main)),dict(zip(V,alt)),t,H)


class TestView(unittest.TestCase):
    def test_main_priority(self):
        s=compare_local(P,Q,P)
        self.assertEqual(s['direct'],[[0,0]])
        self.assertEqual(s['more'],[[1,1]])

    def test_neighbor(self):
        self.assertFalse(compare_local(P+Q,[],Q)['more'])
        self.assertFalse(compare_local(P,[],P[:1]+Q)['more'])

    def test_none(self):
        self.assertFalse(compare_local([],[],Q)['more'])
        self.assertFalse(compare_local(P,P,[])['more'])
        self.assertFalse(compare_local(P,[],[])['more'])

    def test_edges(self):
        for bad in [[L[0],L[0]],L+[((2,0),(7,0))], [((4,0),(4,1))],
                    [((2,0),(4,0)),((2,1),(4,0))],[((2,0),(3,0))]]:
            with self.assertRaises(ValueError):adjacency(V,bad)

    def test_three(self):
        joins=L+[((2,0),(7,0)),((4,0),(7,0))]
        r=run([[],[],Q],[Q,Q,Q],joins)
        self.assertEqual(r['supplemental']['C'],[(2,0),(4,0)])
        self.assertEqual(set(r['group_counts'].values()),{1})
        self.assertIsNone(r['unique_cars'])

    def test_one_supplement(self):
        r=run([Q,[],[]],[[],Q,P[1:]])
        self.assertEqual(r['supplemental']['C'],[(4,0)])
        self.assertEqual(r['group_counts']['A'],r['group_counts']['C'])
        self.assertEqual(r['group_counts']['B'],2)
        self.assertEqual(r['supplemental']['Dsame'],[])

    def test_two_supplements(self):
        r=run([[],[],[]],[Q,Q,[]])
        self.assertEqual(r['supplemental']['C'],[])
        self.assertEqual(r['supplemental']['D'],[(2,0),(4,0)])
        self.assertEqual(r['supplemental']['Dpast'],[(4,0)])
        self.assertEqual(r['group_counts']['D'],1)
        self.assertEqual(r['group_counts']['C'],0)

    def test_no_proposal(self):
        r=run([Q,[],[]],[[],[],[]])
        self.assertFalse(any(r['supplemental'].values()))

    def test_no_location_link(self):
        r=run([Q,[],[]],[[],Q,Q],[])
        self.assertFalse(r['supplemental']['D'])
        self.assertEqual(r['group_counts']['B'],3)

    def test_causal(self):
        r=run([[],Q,[]],[Q,[],[]])
        self.assertFalse(r['supplemental']['Cpast'])
        self.assertEqual(r['supplemental']['C'],[(2,0)])

    def test_matched_budget(self):
        r=run([Q,[],[]],[[],P,[]])
        self.assertEqual(r['supplemental']['D'],[(4,0)])
        self.assertEqual(r['supplemental']['E'],[(4,1)])

    def test_incomplete(self):
        with self.assertRaises(ValueError):run([Q,[]],[Q,[],[]])
        with self.assertRaises(ValueError):run([Q,[],[]],[Q,[],[]],t={2:2,4:45,7:40})

    def test_invalid(self):
        for b in ([[0,2,3,4]],[[1,.1,.5,.7]],[[.2,float('nan'),.5,.9]],[[.2,.2,.5]]):
            with self.assertRaises(ValueError):xy(b)
