"""Pure standard-library audit of public AB01 artifacts. No private inputs are opened."""
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
import json
import re
import sys

from render import bind

if not __debug__:
    raise RuntimeError("Run without -O")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = ROOT/"reports/assignment-bounds"
MANIFEST = REPORT/"sha256sums.txt"
SOURCES = set(""".gitattributes README.md PROTOCOL_ko.md SCORING_ko.md DIAGNOSTIC_ko.md ABLATION_ko.md
ab_store.py constraints.py trajectories.py infer.py score.py audit.py stress.py ablate.py publish.py
render.py test_solver.py test_bundle.py check_bundle.py""".split())
REPORTS = set(""".gitattributes README.md validation.md journal.md AB01.mp4 AB01.png index.html metrics.json""".split())


def identity(a):
    n = a["n"]
    assert n > 0 and a["raw"] == a["moving"]+a["stationary"]+a["unknown"]
    assert 0 <= a["truth"] <= a["raw"] and a["opposite_rows"] <= a["opposite"] <= a["pairs"]
    for tag in ("raw","W","lock","Q"):
        if tag+"_invalid" not in a:
            continue
        s = {k[len(tag)+1:]:v for k,v in a.items() if k.startswith(tag+"_")}
        assert s["valid"]+s["invalid"] == n == s["feasible"]+s["infeasible"]
        assert s["invalid"] == s["outside"]+s["false_safety"]
        assert s["outside"] == s["above"] + s["below"] + s["infeasible"]
        assert 0 <= s["width"] == s["hi"]-s["lo"] <= s["raw_paired"]
        assert s["single_bad"] <= s["single"] <= s["feasible"]
        assert s["productive"] <= s["smaller"] <= s["feasible"]
    assert a["raw_invalid"] == 0 and a["W_invalid"] == a["opposite_rows"]
    assert a["raw_hi"] == a["W_hi"] == a["raw"]
    if "P_wrong" not in a:
        assert a["all_cars"] == a["hidden"]+a["truth"] and a["W_miss_all"] == n
        return
    for name in "ACDEVP":
        s = {k[2:]:v for k,v in a.items() if k.startswith(name+"_")}
        assert s["correct"]+s["wrong"] == s["links"]
        assert s["correct"]+s["missed"] == a["pairs"]
        assert s["exact"] == s["joint"]+s["deceptive"]
        assert s["exact"]+s["low"]+s["high"] == n
        assert s["wrong_rows"] <= s["wrong"] and s["abs"] >= n-s["exact"]
        assert s["no_overlap_wrong"] <= a["no_shared"]
    assert a["new_correct"] == a["P_correct"]-a["D_correct"]
    assert a["new_wrong"] == a["P_wrong"]-a["D_wrong"]
    assert a["P_joint"]-a["D_joint"] == a["joint_gain"]-a["joint_loss"]
    assert a["Q_hi"] == a["lock_hi"] and a["lock_lo"] <= a["Q_lo"]
    assert a["A_abs"] == a["raw"]-a["truth"]
    assert a["P_abs"] == a["lock_hi"]-a["truth"] and a["P_wrong"] == 0


def numeric(obj):
    if isinstance(obj, dict):
        return all(re.fullmatch(r"[A-Za-z0-9_/]+", k) and numeric(v) for k,v in obj.items())
    return obj is None or type(obj) in (bool, int) and obj >= 0


def arithmetic(meta):
    assert meta["study"] == "AB01" and meta["base"] == "1bbdf9a"
    assert len(meta["pins"]) == 5 and all(re.fullmatch("[0-9a-f]{64}", x) for x in meta["pins"].values())
    data = meta["data"]
    assert numeric(data)
    series = data["primary"]
    assert set(series) == {"O","N","road","ideal","noisy","bottom","visible_center"}
    assert sum(t["n"] for t in series.values()) == 85508
    assert len(data["strata"]) == 19
    for group, a in series.items():
        subset = [v for k,v in data["strata"].items() if k.startswith(group+"/")]
        identity(a)
        for sub in subset:
            identity(sub)
        assert all(sum(r[k] for r in subset) == x for k,x in a.items())
    o = series["O"]
    assert (o["n"],o["pairs"],o["new_correct"],o["W_invalid"]) == (11664,205740,696,201)
    assert (o["D_joint"],o["P_joint"],o["D_abs"],o["P_abs"]) == (1092,1212,150274,149594)
    assert (series["N"]["n"],series["road"]["n"],series["road"]["pairs"]) == (68040,2148,44)
    both = [series[k] for k in ("O","N","road")]
    expected = dict(more_correct=o["P_correct"]>o["D_correct"], lower_error=o["P_abs"]<o["D_abs"],
                    replicated=sum(v["new_correct"]>0 for k,v in data["strata"].items()
                                   if k.startswith("O/")) >= 2,
                    beat_delay=data["control"]["O"]["current_correct"]>data["control"]["O"]["delayed_correct"],
                    no_new_wrong=all(g["new_wrong"]==0 for g in both),
                    no_fewer_joint=all(g["P_joint"] >= g["D_joint"] for g in both))
    assert data["gates"]["P"]["checks"] == expected
    for key in ("W","Q"):
        rec = list(series.values()) if key=="W" else both
        assert data["gates"][key]["checks"] == {
            "narrower":o[key+"_width"] < o[key+"_raw_paired"],
            "compatible": all(x[key+"_invalid"]==0 for x in rec),
            "feasible": all(x[key+"_infeasible"]==0 for x in rec)}
    for k,result in data["gates"].items():
        assert result["pass_all"] == all(result["checks"].values()) == (k=="P")
    audit = data["audit"]
    n = sum(row["n"] for row in both)
    c = audit["counts"]
    assert c["graphs"] == 6*n and c["verified"] == n+3656
    assert c["ranges"] == 4*n+2*(3656+c["site"])
    for family in ("O","N","road"):
        chain = [audit["chain"][family][key] for key in ("both","past","moving","C","E","V")]
        assert chain == sorted(chain, reverse=True)
        controls = data["control"][family]
        for group in ("current", "delayed"):
            assert controls[group+"_links"] == controls[group+"_correct"] + controls[group+"_wrong"]
        cells = data["contrast"][family]
        for mode in "CE":
            for outcome in ("correct","wrong"):
                vals = [cells[mode+x][outcome] for x in ("1A","1M","2A","2M")]
                assert min(vals[1:3]) >= vals[3] and max(vals[1:3]) <= vals[0]
    assert [audit["jitter"]["O"][k]["correct"] for k in ("standard","noise","lag100","lag300")] == [
        860,220,544,57]
    assert audit["repeated"]["O_new"]["scene_tracks"] == 36
    s = data["site"]
    assert s["n"] == c["site"] == 2901 and s["hi"] == s["panel1"]+s["panel2"]+s["panel3"]
    assert s["hi"] == s["stationary"]+s["moving"]+s["unknown"] == 78204
    assert s["raw_width"] == s["hi"]-s["lo"] and s["width"] == s["hi"]-s["lower"]
    assert s["eligible"] == s["narrower"] == 0 and s["facility"] is s["physical_positions"] is None


def paths():
    for folder, names in ((HERE,SOURCES), (REPORT,REPORTS)):
        present = {p.name for p in folder.iterdir() if p.name!="__pycache__" and p != MANIFEST}
        assert present == names, (present-names,names-present)
        for name in sorted(names):
            path = folder/name
            assert path.is_file() and not path.is_symlink() and path.resolve().parent == folder
            yield path


def manifest(create=False):
    links = 0
    rows = []
    for p in paths():
        payload = p.read_bytes()
        if p.suffix == ".md":
            for href in re.findall(r"\]\(([^)]+)\)", payload.decode()):
                u = urlsplit(href)
                if u.scheme == "https":
                    continue
                target = (p.parent/u.path).resolve()
                assert not u.scheme and target.is_relative_to(ROOT) and (target.is_file() or create and target == MANIFEST), href
                links += 1
        if p.suffix not in (".mp4",".png"):
            assert not re.search(rb"(?i)(?:[a-z]:\\users\\|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----)",payload), p.name
            assert b"\r" not in payload
        rows.append(sha256(payload).hexdigest()+"  "+p.relative_to(ROOT).as_posix())
    print("Local links:", links, "hashed files:", len(rows))
    return ("\n".join(sorted(rows,key=lambda r:r[66:]))+"\n").encode()


def check(create):
    arithmetic(json.loads((REPORT/"metrics.json").read_bytes()))
    bind(False)
    expected = manifest(create)
    if create:
        assert not MANIFEST.is_symlink()
        MANIFEST.write_bytes(expected)
        assert expected == manifest()
    assert MANIFEST.read_bytes() == expected
    print("AB01 totals, gates, HTML, links and SHA-256 verified")


if __name__ == "__main__":
    check(sys.argv[1:] == ["--create"])
