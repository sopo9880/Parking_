"""Public CM01 verification. Standard library only; no local vehicle data or network."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re

if not __debug__:
    raise RuntimeError("Enable assertions; do not run with -O")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = ROOT/"reports"/"consensus-memory"
MANIFEST = REPORT/"sha256sums.txt"
CODE = set(""".gitattributes PROTOCOL_ko.md DIAGNOSTIC_ko.md README.md memory.py cm_predict.py
perturb.py cm_field.py cm_public.py cm_diagnostic.py cm_witness.py cm_run.py cm_audit.py
cm_release.py test_memory.py test_diagnostic.py demo.py synth.py brief.html vault.py check_bundle.py""".split())
PAGES = set(""".gitattributes README.md validation.md journal.md metrics.json audit.json index.html
fixture.json field.png trace.png witness.png comparison.mp4""".split())
BINARY = {".png", ".mp4"}
ARMS = {"U", "N", "Q", "F", "D", "H"}


def aggregate(v):
    if isinstance(v, dict):
        for k, z in v.items():
            assert k.isascii() and k.replace("_", "").isalnum()
            assert k.lower() not in {"uid", "key", "phone", "address", "filename", "filepath", "pixel",
                                     "image", "token", "timestamp", "lat", "lon", "bbox", "points_raw"}
            aggregate(z)
    elif isinstance(v, list):
        assert len(v) <= 6
        for z in v:
            aggregate(z)
    elif v is not None:
        assert type(v) in (bool, int, float) and math.isfinite(v)


def counts(v):
    n, m, a, x = (v[k] for k in ("pred", "truth", "tp", "n"))
    assert v["missed"]+a == m and v["extra"]+a == n
    assert 0 <= v["tp75"] <= a <= min(n, m)
    assert 0 <= v["joint75"] <= v["joint"] <= v["exact"] <= x
    assert v["wrong_at_exact"] == v["exact"]-v["joint"]
    assert v["mae"] == round(v["ae"]/x, 6)
    assert v["f1"] == (round(2*a/(n+m), 8) if n+m else None)
    assert v["precision"] == (round(a/n, 8) if n else None)
    assert v["recall"] == (round(a/m, 8) if m else None)


def statistics():
    m = json.loads((REPORT/"metrics.json").read_bytes())
    audit = json.loads((REPORT/"audit.json").read_bytes())
    aggregate(m)
    aggregate(audit)
    assert all(v["mismatches"] == 0 for v in audit.values())
    assert audit["epfl"]["sparse_matches"]+audit["public"]["sparse_matches"] == 40128
    assert audit["field"]["points"]["checks"] == 810 and audit["field"]["rotated"] == 651
    assert {k for k,v in m["criteria"].items() if not v} == {"positive_increment","epfl_mae","case_f1"}
    f = m["field"]
    assert (f["scheduled"], f["extra"]) == (2461,23)
    for part, size in (("dev", 30), ("hold", 94)):
        assert set(f[part]) == ARMS | {"Med5"}
        for a, v in f[part].items():
            z, panels = v["pooled"], v["panels"]
            assert len(panels) == 3 and z["n"] == 3*size and z["steps"] == 3*(size-1)
            assert z["exact"]+z["over"]+z["under"] == z["n"]
            assert z["mae"] == round(z["ae"]/z["n"],6)
            assert z["sign"]+z["missed"]+z["reversed"] == z["changed"]
            assert z["spurious"] <= z["steps"]-z["changed"]
            assert v["triple"]+v["total_only"] == v["exact_sum"] <= size
            for key in z.keys()-{"mae"}:
                assert sum(q[key] for q in panels) == z[key]
            if part == "hold":
                assert z["changed"] == 16 and sum(f["blocks"][a]) == z["ae"]
                effect = f["effects"][a]
                assert z["spurious"] == 108-effect["fixed"]+effect["induced"]
    for a, t in {"U":(217,108,0), "N":(195,129,5), "D":(214,106,0), "H":(172,107,6)}.items():
        v = f["hold"][a]
        assert (v["pooled"]["ae"], v["pooled"]["spurious"], v["triple"]) == t
    assert all([v["near12"],v["near20"],v["near30"],v["OCCUPIED"]] == [15,39,44,45]
               for v in f["review"].values())
    assert sum(w["added"] for w in f["rf"]["H"]) == 90
    assert not sum(w.get("distinct", 0) for w in f["rf"]["H"])
    assert sum(q["h"] for q in f["evidence"]["hold"]) == 42
    for group in f["evidence"].values():
        for v in group:
            for arm in ("h","q"):
                assert sum(v[arm+"_"+suffix] for suffix in ("pair","assist","hold")) == v[arm]
    t = m["diagnostic"]["field"]
    for r in [*f["shifts"].values(),t["roll_q_only"],t["roll_d_only"]]:
        assert r["strictly_won"]+r["lost"]+r["tied"] == r["n"] == 93
        assert r["lo"] <= r["median"] <= r["hi"]
    assert t["R"] == f["hold"]["D"] and t["roll_q_only"]["tied"] == 51
    e = m["external"]
    assert e["observed"]-e["unavailable"] == 649
    for a in ARMS:
        v = e["results"]["all"][a]
        assert v["n"] == 649 and e["triples"][a]["n"] == 1798
        for k in ("ae","n","tp","truth","pred","joint","exact"):
            assert sum(e["results"]["cam"+str(i)][a][k] for i in range(6)) == v[k]
    s, d = m["stress"], m["diagnostic"]["stress"]
    for scope in (s["results"],s["by_source"],e["results"],d["scores"]):
        for group in scope.values():
            for v in group.values():
                counts(v)
    for tag, case in s["samples"].items():
        for a in ARMS:
            x, y = s["results"][tag][a], s["all_views"][tag][a]
            assert x["n"] == 21*case["labeled"] and y["steps"] == 20*case["scenes"]
            assert x["steps"] == 20*case["labeled"] and x["spurious"] <= x["steps"]
            assert y["spurious"] <= y["steps"]
            for k in ("n","tp","pred","truth","ae","spurious","joint"):
                assert sum(g[a][k] for name,g in s["by_source"].items() if name.endswith("_"+tag)) == x[k]
    assert sum(v["n"] for v in m["inference"]["primary"].values()) == 8316
    assert m["inference"]["witness"]["calls"] == d["calls"] == 357
    for src, groups in d["supports"].items():
        score = d["scores"][src]
        for a, q in groups.items():
            assert q["additional"] == score[a]["tp"]-score["D"]["tp"]
            assert q["total"] == score[a]["pred"]-score["D"]["pred"]
            assert q["total"] == sum(q[k] for k in ("residual","overlaps_claimed","competed","no_hit"))
            assert q["both_supported"] <= q["residual"] <= q["additional"] <= q["total"]
    assert d["supports"]["all"]["H"]["additional"] == 85
    assert d["supports"]["all"]["R"]["additional"] == 26
    assert d["scene_reach"]["all"]["R"]["gained_tp"] == 2
    trace = json.loads((REPORT/"fixture.json").read_bytes())
    assert len(trace) == 24 and [i for i,x in enumerate(trace) if x[2] == 2] == list(range(5,22))
    assert all(len(row) == 3 and set(row) <= {0,1,2} for row in trace)
    template = (HERE/"brief.html").read_text(encoding="utf8")
    expected = template.replace("__METRICS__", json.dumps(m, ensure_ascii=False, separators=(",", ":")))
    assert (REPORT/"index.html").read_bytes() == expected.replace("__FIXTURE__", json.dumps(trace)).encode()


def validate_files():
    hashes = {}
    for folder, wanted in ((HERE,CODE), (REPORT,PAGES)):
        assert folder.resolve().is_relative_to(ROOT) and not folder.is_symlink()
        got = {f.name for f in folder.iterdir() if f != MANIFEST and f.name != "__pycache__"}
        assert got == wanted, got.symmetric_difference(wanted)
        for name in sorted(wanted):
            path = folder/name
            assert not path.is_symlink() and path.resolve().parent == folder
            raw = path.read_bytes()
            assert 0 < len(raw) < 8_000_000
            if path.suffix == ".png":
                assert raw.startswith(b"\x89PNG\r\n\x1a\n") and b"eXIf" not in raw
            elif path.suffix == ".mp4":
                assert raw[4:8] == b"ftyp" and b"vide" in raw and b"soun" not in raw
            else:
                # Git may use CRLF for unrelated files; these folders have explicit LF rules.
                src = raw.decode("utf8")
                assert "\r" not in src and "\x00" not in src
                assert not re.search(r"(?i)(?:[a-z]:[\\/]users[\\/]|gh[pousr]_[a-z0-9]{20}|[\w.+-]+@[\w.-]+\.[a-z]{2,})", src)
                if path.suffix == ".html":
                    assert "connect-src 'none'" in src and not re.search(r"(?i)\b(?:https?:|fetch\(|XMLHttpRequest|WebSocket)", src)
                if path.suffix == ".md":
                    for ref in re.findall(r"\]\(([^)]+)\)", src):
                        target = (folder/ref.split("#")[0]).resolve()
                        assert target.is_relative_to(ROOT) and target.is_file(), ref
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return "".join(f"{hashes[k]}  {k}\n" for k in sorted(hashes)).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    statistics()
    output = validate_files()
    if parser.parse_args().write:
        assert not MANIFEST.is_symlink()
        MANIFEST.write_bytes(output)
    assert MANIFEST.read_bytes() == output
    print("CM01: public arithmetic, offline page, link targets and", len(output.splitlines()),
          "SHA-256 entries verified")
