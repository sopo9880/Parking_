"""Verify deterministic evaluation and conversion invariants used by study 82."""
import unittest

import numpy as np

from detect82 import normalized,simple_merge
from public82 import metrics
from restore82 import temporal
from score82 import count_stats


def box(xyxy,score=.9):
    return {"box":list(xyxy),"score":score,"class":2}


class Study82Test(unittest.TestCase):
    def test_rectification_downscale_preserves_coordinates(self):
        im=np.zeros((540,960,3),np.uint8)
        source=[box((100,60,260,240))]
        self.assertEqual(normalized(source,im,"native",None)[0]["box"],[50,30,130,120])

    def test_duplicate_detection_counts_as_false_positive(self):
        r=metrics([([([0,0,10,10],0,0)],[],[box((0,0,10,10)),box((0,0,10,10),.7)])])
        self.assertEqual((r["TP"],r["FP"],r["duplicates_subset"]),(1,1,1))
        self.assertAlmostEqual(r["precision"],.5)

    def test_soft_nms_retains_a_reranked_partial_overlap(self):
        det=[box((0,0,12,10)),box((3,0,15,10),.7)]
        self.assertEqual(len(simple_merge(det,"nms",.55,.25)),1)
        self.assertEqual(len(simple_merge(det,"soft",.55,.25)),2)
        self.assertLess(simple_merge(det,"soft",.55,.25)[1]["score"],.7)

    def test_causal_temporal_static_outcome(self):
        im=np.tile(np.arange(48,dtype=np.uint8)[None,:,None],(32,1,3))
        same=temporal([im,im,im],"denoise")
        self.assertTrue(np.array_equal(im,same))
        self.assertEqual(temporal([im,im,im],"sr").shape,(64,96,3))

    def test_count_scores_distinguish_bias_and_absolute_error(self):
        score=count_stats([3,7,6],[4,5,6])
        self.assertAlmostEqual(score["mae"],1)
        self.assertAlmostEqual(score["bias"],1/3)
        self.assertAlmostEqual(score["under"],1/3)
        self.assertAlmostEqual(score["over"],1/3)


if __name__=="__main__":
    unittest.main()
