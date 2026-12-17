"""Whitelist aggregates. Never copy a row, path, image, camera matrix, or private ledger."""
import json
import re
import sys
from ab_store import WORK, REPORT, load, pinned, code, sha
from score import checked_data, SEAL
from audit import SCORES, STRESS

AUDIT = "9e160b61613ef5775c2fd0290d94e2e0f350685b23de121e4914ead52a3a45a6"
FACT = "b720f0c59ee48d52dca1ab21281712a0c113dc059694e60ccc5286e2164e0602"


def allowed(x):
    if type(x) is dict:
        return all(re.fullmatch(r"[A-Za-z0-9_/]+", k) and allowed(v) for k,v in x.items())
    return x is None or type(x) in (bool, int)


def aggregates():
    checked_data()
    out = load(pinned(WORK/"scores.json", SCORES))
    diag = load(pinned(WORK/"audit.json", AUDIT))
    fact = load(pinned(WORK/"factorial-score.json", FACT))
    pin = load(pinned(WORK/"factorial-seal.json", fact["seal"]))
    assert pin["code"] == code(["ABLATION_ko.md","ablate.py"]) and pin["original"] == SEAL
    pinned(WORK/"factorial.json.gz", pin["records"])
    assert diag["code"] == code(["audit.py"]) and diag["scores"] == SCORES
    assert diag["stress"] == STRESS and out["decisions"] == SEAL
    assert out["code"] == code(["score.py"])
    test = load(pinned(WORK/"stress-seal.json", STRESS))
    assert test["code"] == code(["DIAGNOSTIC_ko.md","stress.py"])
    pinned(WORK/"stress.json.gz", test["records"])
    fields = ("primary", "strata", "control", "site", "gates", "coordinate_ties")
    data = {k: out["metrics"][k] for k in fields}
    data.update(audit=diag["audit"], contrast=fact["summary"])
    first, second = data["site"].pop("forms")
    data["site"].update(first_submissions=first, second_submissions=second)
    assert allowed(data)
    return dict(study="AB01", base="1bbdf9a", pins=dict(decisions=SEAL, scores=SCORES,
               audit=AUDIT, stress=STRESS, contrast=FACT), data=data)


def main(write=False):
    target = REPORT/"metrics.json"
    payload = (json.dumps(aggregates(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if write:
        if target.is_symlink() or target.resolve().parent != REPORT:
            raise ValueError("Unexpected output path")
        if not target.exists():
            with target.open("xb") as f:
                f.write(payload)
    assert target.read_bytes() == payload
    print("AB01 public aggregates match all sealed stages", sha(target))


if __name__ == "__main__":
    main(sys.argv[1:] == ["--write"])
