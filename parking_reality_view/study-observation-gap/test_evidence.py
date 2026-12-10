"""Evidence tests for nuisance changes, spatial support, and ambiguous components."""
import unittest
import numpy as np

from assess8 import dominant, direction
from pixels import coherent, mask_boxes


class EvidenceTests(unittest.TestCase):
    def test_global_color_shift_is_removed(self):
        image=np.zeros((20,20,3),dtype=np.uint8)
        shifted=image+20
        self.assertIsNone(dominant(image,shifted,8,10,12))

    def test_two_equal_regions_are_ambiguous(self):
        a=np.zeros((40,40),dtype=np.uint8)
        b=a.copy()
        b[:5,:5]=25
        b[12:17,20:25]=25
        self.assertIsNone(dominant(a,b,8,10))

    def test_coherent_blob_moves_without_optical_flow(self):
        a=np.zeros((40,40),dtype=np.uint8)
        b=a.copy()
        c=a.copy()
        b[4:9,3:8]=50
        c[4:9,13:18]=50
        self.assertTrue(np.allclose(direction([a,b,a,c],8,10),(1,0)))
        self.assertEqual(int(coherent(b>0,20).sum()),25)
        self.assertEqual(int(mask_boxes([[0,0,8,8]],40,40).sum()),64)


if __name__=="__main__":
    unittest.main()
