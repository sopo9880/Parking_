"""Check that the hold uses a class split at one edge and preserves separate vehicles."""
import unittest

from hold import boundary_alias,separates


def event(camera,chain,coordinates,category):
    return {"camera":camera,"chain":chain,
            "path":[[t,[x,100,r,180,.9,category]] for t,x,r in coordinates]}


class HoldTests(unittest.TestCase):
    def setUp(self):
        self.cfg={"coincident_box_iou_min":.95,"shared_edge_margin_px":2}
        self.old=event("view","old",[(1,400,720),(2,450,864)],2)
        self.new=event("view","new",[(2,450,864),(3,504,864)],5)

    def test_near_identical_cross_class_boxes_are_a_hypothesis(self):
        evidence=boundary_alias(self.old,self.new,self.cfg)
        self.assertEqual(evidence["shared_capture_s"],2)
        self.assertEqual(evidence["coincident_box_iou"],1)

    def test_timing_and_similar_motion_across_cameras_do_not_trigger_hold(self):
        self.new["camera"]="another"
        self.assertIsNone(boundary_alias(self.old,self.new,self.cfg))

    def test_distinct_boxes_disqualify_edge_hypothesis(self):
        self.new["path"][0][1][1]=680
        self.assertIsNone(boundary_alias(self.old,self.new,self.cfg))
        chains={"view":{"old":[[2,[10,10,30,30]],[3,[15,10,35,30]],[4,[20,10,40,30]]],
                        "new":[[2,[60,10,80,30]],[3,[65,10,85,30]],[4,[70,10,90,30]]]}}
        self.assertFalse(separates(self.old,self.new,chains,3,2))
        self.assertTrue(separates(self.old,self.new,chains,4,2))


if __name__=="__main__":
    unittest.main()
