
import unittest

import cv2
import numpy as np

from compare import behavior, behavior_matches, event_states, unambiguous
from geometry import Coordinates, vehicle_flow


class CoordinatesTest(unittest.TestCase):
    def test_anisotropic_edges_and_round_trip(self):
        axes=Coordinates((864,486),(216,122))
        np.testing.assert_allclose(axes.boxes([0,0,864,486]),[0,0,216,122])
        pts=np.array([[17.,42.],[863.,485.]])
        np.testing.assert_allclose(Coordinates(axes.target,axes.source).points(axes.points(pts)),pts)
        self.assertNotEqual(float(axes.points([0,486])[1]),486/4)

    def test_clip_negative_bounds_and_empty_crop(self):
        axes=Coordinates((864,486),(216,122))
        image=np.zeros((122,216,3),np.uint8)
        self.assertEqual(axes.bounds([-4,-5,864,486]),(0,0,216,122))
        self.assertEqual(axes.crop(image,[400,240,600,360]).shape,(31,50,3))
        self.assertIsNone(axes.crop(image,[900,12,1000,64]))
        self.assertIsNone(axes.crop(image,[10,9,8,20]))
        with self.assertRaises(ValueError):
            axes.crop(np.zeros((486,864)),[5,5,100,100])

    def test_labels_preserve_type_and_ids(self):
        axes=Coordinates((864,486),(216,122))
        large=np.zeros((486,864),np.uint8)
        large[126:367,210:441]=3
        small=axes.mask(large)
        self.assertEqual(small.shape,(122,216))
        self.assertEqual(set(np.unique(small)),{0,3})
        self.assertEqual(axes.mask(large.astype(bool)).dtype,np.bool_)

    def test_flow_and_mask_share_cache_coordinates(self):
        rng=np.random.default_rng(3)
        image=np.zeros((122,216),np.uint8)
        image[35:75,95:145]=rng.integers(30,221,size=(40,50),dtype=np.uint8)
        moved=cv2.warpAffine(image,np.float32([[1,0,3],[0,1,2]]),(216,122))
        axes=Coordinates((864,486),(216,122))
        result=vehicle_flow(image,moved,[350,120,598,320],axes)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result,[3,2],atol=.35)


def motion(vectors,offset=0):
    return {i*.5+offset:(np.array(vector),np.linalg.norm(vector)) for i,vector in enumerate(vectors)}


class MatchingTest(unittest.TestCase):
    def test_yaw_and_sync_offset_preserve_behavior(self):
        source=[(.7,0)]*4+[(0,0)]*3+[(.7,0)]*4+[(0,.6)]*5
        transformed=[(-y*.8,x*.8) for x,y in source]
        tokens=behavior_matches(behavior(motion(source)),behavior(motion(transformed,.5)))
        self.assertIn("TURN",tokens)
        self.assertTrue({"STOP","RESUME"}.intersection(tokens))

    def test_different_vehicle_same_timing_without_turn_and_pause(self):
        constant=[(.8,0)]*20
        changing=[(.8,0)]*5+[(0,0)]*4+[(0,.8)]*5
        tokens=behavior_matches(behavior(motion(constant)),behavior(motion(changing)))
        self.assertEqual(tokens,[])

    def test_lookalike_crossing_is_rejected_with_competing_evidence(self):
        self.assertFalse(unambiguous([("source","target",.90),("source","lookalike",.88)]))

    def test_known_same_and_wrong_match_counts(self):
        truth={("a","b"),("c","d")}
        scored=[("a","b",.95),("c","d",.91),("a","x",.80),("c","y",.79)]
        linked=set(unambiguous(scored))
        self.assertEqual(len(linked&truth),2)
        self.assertEqual(len(linked-truth),0)

    def test_indistinguishable_unique_wrong_pair_is_not_identifiable(self):
        # A unique high-scoring false match cannot be rejected from this evidence.
        self.assertEqual(unambiguous([("different_1","different_2",.95)]),[("different_1","different_2")])

    def test_occlusion_then_verified_handoff_reacquires(self):
        rows=event_states([("a","b",10,13,True)])
        self.assertEqual([row["state"] for row in rows],["LOCAL_LOST","HANDOFF_PENDING","CROSS_CAMERA"])
        self.assertEqual(rows[-1]["t"],13)

    def test_pending_without_geometry_never_becomes_global_loss(self):
        rows=event_states([("a","b",10,13,False),("a","c",10,14,False)])
        self.assertEqual([row["state"] for row in rows],["LOCAL_LOST","HANDOFF_PENDING","UNRESOLVED_LOST"])

    def test_end_of_video_preserves_uncertainty(self):
        rows=event_states([("a","b",1228,1229,False)])
        self.assertEqual([row["state"] for row in rows],["LOCAL_LOST","HANDOFF_PENDING"])


if __name__=="__main__":
    unittest.main(verbosity=2)
