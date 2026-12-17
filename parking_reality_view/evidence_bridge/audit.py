"""Recompute published totals from local locked records without importing the primary scorers."""
from argparse import ArgumentParser
from localio import REPORT, read, save, sha, fingerprint
from audit_places import verify_places
from audit_times import verify_times


def main():
    parser = ArgumentParser()
    parser.add_argument("--publish-summary", action="store_true")
    args = parser.parse_args()
    metrics = REPORT / "metrics.json"
    data = read(metrics)
    assert fingerprint(*data["evaluation"].keys()) == data["evaluation"]
    report = dict(metrics=sha(metrics), implementation=fingerprint("audit.py", "audit_places.py", "audit_times.py"),
                  places=verify_places(data["places"]), **verify_times(data["series"], data["diagnostic"]),
                  mismatches=0)
    target = REPORT / "audit.json"
    if args.publish_summary:
        save(target, report, True)
    assert read(target) == report
    print("Verified: no discrepancies", report["places"], report["site"], report["epfl"])


if __name__ == "__main__":
    main()
