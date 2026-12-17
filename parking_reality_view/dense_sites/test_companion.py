"""The companion stage retains precedence; no synthetic observation carries an ID."""
import unittest
from companion import merge
from layer import rects
from test_ds import A,B,C


class Combined(unittest.TestCase):
    def test_keep_d(self):
        b,n=merge(rects([A,B]),rects([B,C]),rects([]))
        self.assertEqual((b.tolist(),n),([A,B,C],2))

    def test_i_precedes_both(self):
        b,n=merge(rects([A,B]),rects([B,C]),rects([B]))
        self.assertEqual((b.tolist(),n),([A,C],1))

    def test_no_double(self):
        b,n=merge(rects([A]),rects([A]),rects([A]))
        self.assertEqual((b.tolist(),n),([],0))

    def test_empty_d(self):
        b,n=merge(rects([]),rects([A,B]),rects([B]))
        self.assertEqual((b.tolist(),n),([A],0))

    def test_only_d(self):
        b,n=merge(rects([A]),rects([]),rects([]))
        self.assertEqual((b.tolist(),n),([A],1))

    def test_no_anchor(self):
        b,n=merge(rects([A]),rects([[14,14,19,17]]),rects([]))
        self.assertEqual((b.tolist(),n),([A],1))


if __name__=="__main__":
    unittest.main()
