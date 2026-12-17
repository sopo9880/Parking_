"""Combine numerical aggregates only. Local credentials, source names and individual rows are out of scope."""
from pathlib import Path
import argparse
import subprocess
import sys

from check_bundle import verify_metrics
from op_replay import sealed
from op_inputs import OUT, ROOT, HERE, DOMAINS, read, save, encode
from op_replay import frozen

PUBLISHED = ROOT / "reports" / "occlusion-probe" / "metrics.json"
AUDITED = ("field","epfl","static","noise","transfer")


def go(*argv):
    subprocess.run([sys.executable,"-B",str(HERE/argv[0]),*argv[1:]],check=True)


def calculate():
    for name in DOMAINS:
        sealed(name)
    frozen()
    # Isolate earlier projects' similarly named imports in their own interpreters.
    go("op_field.py")
    go("op_audit.py","field")
    for subject in ("epfl","static","noise"):
        go("op_public.py",subject)
        go("op_audit.py",subject)
    go("op_extra.py","transfer","sensitivity")
    go("op_audit.py","transfer")
    go("posthoc.py")


def gather():
    data = {k:read(OUT/(k+"-summary.json")) for k in (*AUDITED,"sensitivity","concentration")}
    data["audits"] = {k:read(OUT/("audit-"+k+".json")) for k in AUDITED}
    field, static = data["field"], data["static"]
    p,h = [field["hold"][k] for k in ("P","H")]
    positions = field["points"]["P"]
    tests = dict(error=p["pooled"]["ae"] < h["pooled"]["ae"],
                 false_changes=p["pooled"]["spurious"] <= h["pooled"]["spurious"],
                 simultaneous=p["triple"] >= h["triple"],
                 new_point=positions["gain_H"] >= 1, no_point_loss=positions["loss_H"] == 0)
    for name, entry in (("epfl",data["epfl"]["epfl"]),("cnr",static["cnr_rest"]),
                        ("ndis",static["ndis_rest"])):
        a,b = [entry["scores"][m] for m in ("P","B")]
        tests[name+"_f1"] = a["tp"]*(b["pred"]+b["truth"]) >= b["tp"]*(a["pred"]+a["truth"])
        tests[name+"_error"] = a["ae"] <= b["ae"]
    pairs = sum(static[k]["evidence"]["P"]["originals_pair"] for k in ("cnr_rest","ndis_rest"))
    tests["two_distinct_photos"] = pairs >= 2
    data["decision"] = dict(tests=tests, passed=all(tests.values()), distinct_photos=pairs)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute",action="store_true")
    parser.add_argument("--export",action="store_true")
    args = parser.parse_args()
    if args.recompute:
        calculate()
    result = gather()
    print("Primary gates",result["decision"])
    if args.export:
        verify_metrics(result)
        save(PUBLISHED,result,True)
    else:
        assert PUBLISHED.read_bytes()==(encode(result,True)+"\n").encode("utf8")
        print("Published metrics match local signed-off aggregates.")
