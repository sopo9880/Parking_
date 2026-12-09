import unittest

import numpy as np

from association import LocalEpisode, ReferenceTracker
from prepare import box_iou


def detection(x):
    return [x-35,160,x+35,200,.85,2]


class AssociationTest(unittest.TestCase):
    def test_stationary_vehicle_never_gets_an_identity_without_seed(self):
        gray=np.zeros((122,216),np.uint8)
        boxes=np.asarray([detection(200)],np.float32)
        for mode in ("legacy","stationary_veto","combined"):
            episode=LocalEpisode(mode,2)
            for i in range(10):
                self.assertIsNone(episode.feed(i/2,boxes,gray))
            self.assertIsNone(episode.last)
        for mode in ("bytetrack","botsort","botsort_appearance"):
            episode=ReferenceTracker(mode,2)
            for i in range(4):
                self.assertIsNone(episode.feed(i/2,boxes,gray))
            self.assertIsNone(episode.identity)

    def test_combined_rejects_known_stationary_neighbor_after_loss(self):
        blank=np.zeros((122,216),np.uint8)
        stationary=detection(228)
        for method,expected in (("legacy",0),("stationary_veto",None),("combined",None)):
            track=LocalEpisode(method,5)
            for i,x in enumerate((120,138,156,174,193)):
                current=np.asarray([detection(x),stationary],np.float32)
                self.assertEqual(track.feed(i*.2,current,blank,0 if i<2 else None),0)
            self.assertEqual(track.feed(1.,np.asarray([stationary],np.float32),blank),expected)

    def test_overlap_with_disjoint_shapes(self):
        self.assertEqual(box_iou([0,0,2,2],[2,0,4,2]),0)


if __name__=="__main__":
    unittest.main()
