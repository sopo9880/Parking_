
import unittest

import numpy as np

from survey import project, validate_matrix


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.matrix=np.array([[.94,.10,57],[-.035,1.03,18],[.00008,.00011,1.]])
        self.fa=np.array([[112,120],[245,114],[339,143],[468,155],[532,228],[398,250],[251,276],[155,263]],np.float32)
        self.ha=np.array([[101,155],[229,181],[325,180],[509,186],[310,315],[164,310]],np.float32)
        self.fb=project(self.matrix,self.fa).astype(np.float32)
        self.hb=project(self.matrix,self.ha).astype(np.float32)

    def junctions(self,points):
        a=np.eye(2)
        p=np.array([point+a*12 for point in points])
        q=project(self.matrix,points)
        dirs=project(self.matrix,p).reshape(-1,2,2)-q[:,None,:]
        dirs/=np.linalg.norm(dirs,axis=2,keepdims=True)
        return [(point,*a) for point in points],[(point,*v) for point,v in zip(q,dirs)]

    def test_known_plane_and_independent_points(self):
        structure=(self.junctions(self.fa),self.junctions(self.ha))
        learned,info=validate_matrix(self.fa,self.fb,self.ha,self.hb,structure)
        self.assertTrue(info["verified"],info)
        unseen=np.array([[284,204],[470,205]],float)
        np.testing.assert_allclose(project(learned,unseen),project(self.matrix,unseen),atol=.02)

    def test_wrong_repeat_on_heldout_points_is_rejected(self):
        learned,info=validate_matrix(self.fa,self.fb,self.ha,self.hb+np.array([36,0]),
                                     (self.junctions(self.fa),self.junctions(self.ha)))
        self.assertIsNone(learned)
        self.assertEqual(info["reason"],"INDEPENDENT_GEOMETRY_REJECTED")

    def test_collinear_and_under_supported_no_fit(self):
        bad=self.fa.copy()
        bad[:,1]=180
        _,info=validate_matrix(bad,self.fb,self.ha,self.hb,())
        self.assertEqual(info["reason"],"INSUFFICIENT_SPATIAL_SPREAD")
        _,info=validate_matrix(self.fa,self.fb,self.ha[:3],self.hb[:3],())
        self.assertEqual(info["reason"],"INSUFFICIENT_SPLIT_CORRESPONDENCES")

    def test_position_alone_is_not_structural_validation(self):
        learned,info=validate_matrix(self.fa,self.fb,self.ha,self.hb,(([],[]),([],[])))
        self.assertIsNone(learned)
        self.assertEqual(info["reason"],"NO_DISTINCT_STRUCTURAL_SUPPORT")


if __name__=="__main__":
    unittest.main(verbosity=2)
