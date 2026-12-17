"""Mutually exclusive post-hoc counters on artificial stationary and replaced boxes."""
import unittest
from test_exchange import A,Z,pair
from failure import attribution


def run(record,new,before=True,after=True,detected=True):
    row=lambda ids:dict(cars=[[1,1,10,10,k,100] for k in ids],zone=Z)
    inp=([A],[A] if detected else [])
    p=pair(*inp,[A] if before else [],[A] if after and detected else [])
    data=dict(inputs=[dict(boxes=b) for b in inp],choices=p)
    return attribution(row(record),row(new),data,dict(B=.30))


class Diagnostic(unittest.TestCase):
    def test_static(self):
        s=run([1],[1])
        self.assertEqual(s['false'],{'same_id':1})
        self.assertEqual(s['counts']['without_reference_false'],1)

    def test_correct(self):
        s=run([1],[2])
        self.assertEqual(s['false'],{})
        self.assertEqual(s['miss'],{})
        self.assertEqual(s['counts']['max_linked'],1)

    def test_silence(self):
        self.assertEqual(run([1],[2],False,False)['miss'],{'silent':1})

    def test_half(self):
        self.assertEqual(run([1],[2],True,False)['miss'],{'one_way':1})

    def test_missing(self):
        s=run([1],[2],detected=False)
        self.assertEqual(s['miss'],{'no_detection':1})
        self.assertEqual(s['counts']['max_linked'],0)

    def test_one_reference(self):
        self.assertEqual(run([1],[])['false'],{'only_gone':1})
        self.assertEqual(run([],[1])['false'],{'only_new':1})


if __name__=='__main__':
    unittest.main()
