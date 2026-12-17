"""Independent small-case oracles: enumerate partitions, not the analytic formula."""
from itertools import product
import unittest
import numpy as np

from constraints import close, pair_set, interval, predict
from trajectories import previous, trace, witness, align, xy


def enumerate_sets(streams, fixed):
    todo = [(c, i) for c, marks in streams.items() for i in range(len(marks))]
    todo = [v for v in todo if not any(v in g for g in fixed)]
    out = set()

    def legal(group):
        cameras = [c for c, _ in group]
        tags = {streams[c][i] for c, i in group} - {"?"}
        return len(cameras) == len(set(cameras)) and len(tags) <= 1

    def insert(n, groups):
        if n == len(todo):
            out.add(len(groups))
            return
        node = todo[n]
        for i, g in enumerate(groups):
            if legal(g + [node]):
                insert(n+1, groups[:i] + [g + [node]] + groups[i+1:])
        insert(n+1, groups+[[node]])

    if all(legal(g) for g in fixed):
        insert(0, fixed)
    return out


def exhaustive():
    n = 0
    all_strings = ["".join(t) for k in range(3) for t in product("SM?", repeat=k)]
    for marks in product(all_strings, repeat=3):
        streams = dict(enumerate(marks))
        # Enumerate EVERY possible set of nontrivial fixed groups, including conflicts in S/M.
        def locks(points, current):
            if not points:
                yield current
                return
            v, rest = points[0], points[1:]
            yield from locks(rest, current)
            for j, q in enumerate(rest):
                if q[0] == v[0]:
                    continue
                yield from locks(rest[:j]+rest[j+1:], current+[[v, q]])
                for k, r in enumerate(rest[j+1:], j+1):
                    if r[0] not in (q[0], v[0]):
                        yield from locks(rest[:j]+rest[j+1:k]+rest[k+1:], current+[[v, q, r]])

        for fixed in locks([(c, i) for c in streams for i in range(len(streams[c]))], []):
            brute = enumerate_sets(streams, fixed)
            calculated = interval(streams, fixed)
            claimed = set(range(calculated[0], calculated[1]+1)) if calculated else set()
            if brute != claimed:
                raise AssertionError((streams, fixed, brute, calculated))
            n += 1
    return n


class TestBounds(unittest.TestCase):
    def test_full_small(self):
        cases = exhaustive()
        print("Enumerated small constraints:", cases)
        self.assertGreater(cases, 50000)

    def test_inconsistent_motion(self):
        self.assertIsNone(interval({0: "M", 1: "S", 2: "?"}, [[(0, 0), (1, 0)]]))

    def test_empty_and_unknown(self):
        self.assertEqual(interval({0: "", 1: "", 2: ""}), [0, 0])
        self.assertEqual(interval({0: "?", 1: "??", 2: "?"}), [2, 4])

    def test_nonoverlap(self):
        self.assertEqual(interval({0: "M", 1: "SS", 2: "M?"}), [3, 5])

    def test_invalid(self):
        m = {0: "??", 1: "?", 2: "?"}
        for g in [[(0, 0), (0, 1)], [(0, -1), (2, 0)], [(2, 1), (1, 0)]]:
            with self.assertRaises(ValueError):
                interval(m, [g])
        with self.assertRaises(ValueError):
            interval(m, [[(0, 0), (1, 0)], [(0, 1), (1, 0)]])
        with self.assertRaises(ValueError):
            interval({0: "M", 1: "?", 2: "ID"})

    def test_clique_fail_closed(self):
        a, b, c = (0, 0, 1, 0), (1, 0, 2, 0), (0, 0, 2, 0)
        self.assertFalse(close([a, b]))
        self.assertEqual(pair_set(close([b], close([a]))), {a})
        self.assertEqual(pair_set(close([a, b, c])), {a, b, c})
        self.assertFalse(close([a, (0, 1, 1, 0)]))
        z = predict({0: "M", 1: "M", 2: "M"}, dict(C=[a,b,c], D=[a], E=[b,c], V=[b,c]))
        self.assertEqual(z["Q"], [1, 1])
        self.assertEqual(z["counts"]["D"], 2)


class TestMotion(unittest.TestCase):
    def test_no_identity_channel(self):
        with self.assertRaises(ValueError):
            xy([[0., 0., 123.]])
        with self.assertRaises(ValueError):
            xy([[np.nan, 0.]])

    def test_tie_and_reverse(self):
        a = np.array([[.02, 0.], [.08, 0.]])
        self.assertEqual(list(previous(a, [[.05, 0.]])), [-1])
        self.assertEqual(list(previous(a[:1], [[0., 0.], [.04, 0.]])), [-1, -1])
        self.assertEqual(list(previous(a, [[.021, 0.], [.28, 0.]])), [0, -1])

    def test_still_and_moving(self):
        pts = [np.array([[.01*i, 0.], [.70, .30]]) for i in range(12)]
        path = trace(pts, 10, [1, 6, 11])
        self.assertEqual([p[0] for p in path], ["??", "??", "MS"])
        ident = [align(pts[i], pts[i], np.eye(3)) for i in (1, 6, 11)]
        self.assertEqual(witness(ident, path, path, 2), ([(0,0),(1,1)], [(0,0)]))
        del ident[1][0, 0]
        self.assertEqual(witness(ident, path, path, 2), ([(1,1)], []))

    def test_masked_history(self):
        seq = [np.array([[.005*i, 0.]]) for i in range(24)]
        seq[12] = np.empty((0, 2))
        p = trace(seq, 15, [0, 8, 15, 23])
        self.assertEqual([q[0] for q in p], ["?"]*4)
        self.assertEqual(witness([{}]*4, p, p, 3, 10), ([], []))


if __name__ == "__main__":
    unittest.main()
