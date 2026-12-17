"""Regression tests for the aggregate-only audit. No private data needed."""
import unittest

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from tables_ds import load

# Earlier modules put their own check_bundle.py on sys.path.
spec=spec_from_file_location("ds01_bundle",Path(__file__).with_name("check_bundle.py"))
bundle=module_from_spec(spec)
spec.loader.exec_module(bundle)
check_group,check_companion=bundle.check_group,bundle.check_companion
check_close,verify_seals=bundle.check_close,bundle.verify_seals
validate_public,verify_math,verify_media=bundle.validate_public,bundle.verify_math,bundle.verify_media
JSON_NAMES=bundle.JSON_NAMES


class TestPublic(unittest.TestCase):
    def test_round_trip(self):
        reports={k:load(k) for k in JSON_NAMES}
        validate_public(reports)
        verify_seals(reports)
        verify_math(reports,False)
        verify_media(reports["screen"])

    def test_unknown_sample(self):
        for k in ("uid","pixel","xyxy","sec","bbox","day","path","track_id"):
            with self.subTest(k=k),self.assertRaises(ValueError):
                validate_public({"arm":[{k:"item"}]})

    def test_reject_local_media(self):
        with self.assertRaises(ValueError):
            validate_public(["frame.jpg"])

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            validate_public({"f1":float("nan")})

    def test_bad_camera_sum(self):
        s=load("counts")["data"]["S"]
        s["R"]["cameras"]["cnr-camera-4"]["frames"]+=1
        with self.assertRaises(ValueError):
            check_group(s)

    def test_missing_false_positive(self):
        s=load("counts")["data"]["V"]
        s["D"]["total"]["unassigned"]-=1
        with self.assertRaises(ValueError):
            check_group(s)

    def test_lost_alert_not_net(self):
        s=load("counts")["data"]["V"]
        s["D"]["total"]["in_lost"]=0
        with self.assertRaises(ValueError):
            check_group(s)

    def test_overlap(self):
        w=load("companion")
        w["overlap"]["N"]["both"]+=1
        with self.assertRaises(ValueError):
            check_companion(w)

    def test_changed_pass(self):
        w=load("companion")
        w["decisions"]["N"]["passed"]=True
        with self.assertRaises(ValueError):
            check_companion(w)

    def test_bad_crossover(self):
        s={k:load(k) for k in JSON_NAMES}
        s["cross-counts"]["swaps"]["seen-H"]["tiny"]["gained"]+=1
        with self.assertRaises(ValueError):
            verify_math(s,False)

    def test_bad_gate(self):
        s={k:load(k) for k in JSON_NAMES}
        s["results"]["A"]["passed"]=True
        with self.assertRaises(ValueError):
            verify_math(s,False)

    def test_bad_prediction_seal(self):
        s={k:load(k) for k in JSON_NAMES}
        s["w-seal"]["parent"]="0"*64
        with self.assertRaises(ValueError):
            verify_seals(s)

    def test_missing_measurement(self):
        with self.assertRaises(ValueError):
            check_close([None],[0],"undefined must remain undefined")

    def test_no_optimization_drift(self):
        with self.assertRaises(ValueError):
            check_close(True,1,"a count is not a verdict")


if __name__=="__main__":
    unittest.main()
