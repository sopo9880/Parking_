"""Check scale ambiguity, topology gap termination and monitor geometry semantics."""
import unittest
import numpy as np

from functional import replay, synthetic_cases
from joint_vehicle import geometry, make_batch, pack
from sensitivity import panel_remap


class GeometryAndTrackingTests(unittest.TestCase):
    def test_camera_height_vehicle_size_scale_is_not_identifiable(self):
        camera=pack([[365,0,248],[0,365,121],[0,0,1]],[0,-.94,-.342],height=3.2)
        batch=make_batch([{"box":[182,129,231,175],"contact":[211,171],"heading_image":[0.,1.]}])
        dims=np.array([[4.6,1.8,1.6]])
        fit,_,_,valid=geometry(camera,batch,dims)
        self.assertTrue(valid[0])
        translated=camera.copy();translated[5]+=np.log(1.5)
        alt,_,_,_=geometry(translated,batch,dims*1.5)
        np.testing.assert_allclose(fit,alt,atol=1.e-10)

    def test_unchanged_monitor_corners_preserve_pixel_locations(self):
        quad=np.float32([[50,7],[505,11],[528,296],[38,280]])
        pix=np.array([[10,10],[230,200],[451,244]])
        actual=panel_remap(pix,quad,0)
        np.testing.assert_allclose(actual,pix,atol=1.e-5)

    def test_presence_and_real_departure_have_opposite_tradeoffs(self):
        runs=synthetic_cases()
        self.assertEqual(runs["vehicle_stays_2s"]["functional"]["missing"],0)
        self.assertEqual(runs["confirmed_departure_0s"]["functional"]["extra"],10)
        self.assertEqual(runs["confirmed_departure_0s"]["baseline"]["extra"],0)

    def test_replacement_prevents_concurrent_stale_inference(self):
        g={"slots":[{"id":0,"center":[90,100],"vehicle_bbox_proxy":[70,69,110,100]}]}
        boxes=[[{"id":1 if i<10 else 2,"frame":i,"box":[70,69,110,100],"contact":[90,100]}]
               for i in range(12)]
        report=replay(boxes,g)
        self.assertEqual([r["id"] for r in report[-1]],[2])


if __name__=="__main__":
    unittest.main()
