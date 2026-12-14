import unittest

import numpy as np

from diagnose import known_registration
from fuse import combine
from geometry_score import quality, source_boxes
from registration import maps


class GeometryScoring(unittest.TestCase):
    def example(self):
        receipt = [(25, 75, 250, 500), (0, 60, 120, 200), (45, 100, 165, 300)]
        reg = known_registration(receipt, 100)
        # Three views of a known point set, with the first one in the middle.
        detections = [[[110, 60, 170, 110]], [[94, 24, 118, 44]], [[6, 36, 42, 66]]]
        row = dict(registration=reg, references={'native': {'size': (100, 100)}},
                   policies={'fullbox': combine(reg, detections, 'fullbox')},
                   control=dict(pairs=[], cycle_ok=True))
        return row, receipt

    def test_exact_geometry(self):
        row, receipt = self.example()
        coords, complete = source_boxes(row, receipt, 'fullbox')
        self.assertTrue(complete)
        np.testing.assert_allclose(coords, [[47, 12, 59, 22]], atol=1e-8)
        c, e = quality(row, receipt)
        self.assertEqual(c['accepted'], 3)
        self.assertEqual(c['wrong'], 0)
        self.assertLess(max(e), 1e-8)

    def test_displaced_geometry(self):
        row, receipt = self.example()
        row['registration']['pairs'][0]['matrix'][0, 2] += 100
        counts, errors = quality(row, receipt)
        self.assertEqual(counts['wrong'], 1)
        self.assertGreaterEqual(max(errors), 99)


if __name__ == '__main__':
    unittest.main()
