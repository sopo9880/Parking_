"""Combine archived experiment measurements without re-opening reference labels."""
import argparse
import json
from pathlib import Path
from statistics import mean


def read(root, part):
    return json.loads((root/part).read_text(encoding="utf-8"))


def dropout(root):
    result = {}
    for tile, cases in read(root,"stress-final/real-detection-dropout.json").items():
        result[tile] = {}
        for motion in ("all","parked","moving"):
            result[tile][motion] = {}
            for gap in ("all",.5,1,2,3,5,8,15,30):
                items = [case for case in cases if (motion=="all" or motion==case["motion_from_prefix"])
                         and (gap=="all" or gap==case["gap_s"])]
                if not items:
                    continue
                methods = {}
                for method in items[0]["methods"]:
                    rows = [c["methods"][method] for c in items]
                    methods[method] = {
                        "mean_case_recovery_fraction":mean(r["recovery_fraction"] for r in rows),
                        "extra_proxy_object_ticks":sum(r["extra"] for r in rows),
                        "missing_proxy_object_ticks":sum(r["missing"] for r in rows),
                        "id_switches_relative_to_reference_detector":sum(r["id_switches"] for r in rows),
                        "wrong_merges_relative_to_reference_detector":sum(r["wrong_merges"] for r in rows),
                    }
                result[tile][motion][str(gap)] = {"cases":len(items),"methods":methods}
    return result


def run(root):
    lifecycle = read(root,"lifecycle/metrics.json")
    data = {
        "historical_counts":read(root,"historical/metrics.json"),
        "detector_performance":read(root,"detections/metrics.json"),
        "lifecycle_performance":lifecycle,
        "observational_object_tick_unknown_fraction":{},
        "deleted_detection_proxy_results":dropout(root),
        "known_truth_synthetic_results":read(root,"stress-final/synthetic.json"),
        "pixel_intervention_proxy_results":read(root,"image-stress/metrics.json"),
        "stress_elapsed_seconds":read(root,"stress-final/elapsed.json")["elapsed_seconds"],
        "unverified": ["real vehicle identity and object-level missing/duplicates",
                       "real occlusion, departure latency and false exit confirmation",
                       "physical exit, stall topology and generalization"],
    }
    for tile in lifecycle["views"]:
        counts = read(root,f"lifecycle/{tile}/counts.json")
        data["observational_object_tick_unknown_fraction"][tile] = {
            method:sum(x[2] for x in counts[method])/sum(map(sum,counts[method]))
            for method in ("F","F_RAW")
        }
    (root/"metrics.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
