"""Check relative projection and independent track direction recovery."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from geometry79 import ground, line_grid_to_pixel, synthetic, unit
from motion import vanishing_groups
from track import contact_proxy


class ValidationTests(unittest.TestCase):
    def test_distorted_offcenter_world_points(self):
        with TemporaryDirectory() as directory:
            result=synthetic(Path(directory)/"lot")
        self.assertTrue(result["passed"])
        self.assertGreater(result["visible_holdout_points"],50)
        self.assertGreater(result["center_assumption_median_error_camera_heights"],.5)

    def test_above_horizon_has_no_ground_contact(self):
        K=np.array([[380,0,240],[0,380,135],[0,0,1.]])
        points=ground([[80,90],[80,190]],K,[0,-1,0],margin=0.)
        self.assertFalse(np.isfinite(points[0]).any())
        self.assertTrue(np.isfinite(points[1]).all())

    def test_two_world_directions_recovered_on_heldout_tracks(self):
        K=np.array([[390,0,251],[0,370,119],[0,0,1.]])
        rot=np.array([.34,.08,.02])
        segments=[]
        for family in range(2):
            for index,offset in enumerate(np.linspace(-5,5,12)):
                points=([[offset,2.8,6],[offset,2.8,12]] if family==0 else
                        [[-4,2.8,offset+14],[3,2.8,offset+14]])
                pix=cv.projectPoints(np.asarray(points,float),rot,np.zeros(3),K,None)[0][:,0]
                segments.append({"id":family*12+index,"line":pix.tolist()})
        result=vanishing_groups(segments)
        self.assertEqual(result["supported_families"],2)
        self.assertTrue(result["independent_direction_pairs"])
        R,_=cv.Rodrigues(rot)
        for family in result["families"]:
            expected_id_family = family["fitted_ids"][0]//12
            same_direction_errors = [error for ident,error in zip(family["tested_ids"],
                                     family["heldout_endpoint_residual_px"])
                                     if ident//12 == expected_id_family]
            self.assertGreaterEqual(len(same_direction_errors),2)
            self.assertLess(max(same_direction_errors),1e-6)
            recovered=unit(np.linalg.solve(K,line_grid_to_pixel(family["vp_normalized"])))
            cosine=max(abs(recovered @ R[:,j]) for j in (0,2))
            self.assertGreater(cosine,.999999)

    def test_contact_rejects_panel_clipping(self):
        mask=np.zeros((270,480),bool)
        mask[40:100,45:125]=True
        self.assertIsNone(contact_proxy(mask,[0,40,125,100],mask.shape))
        self.assertGreater(contact_proxy(mask,[45,40,125,100],mask.shape)[1],95)


if __name__=="__main__":
    unittest.main()
