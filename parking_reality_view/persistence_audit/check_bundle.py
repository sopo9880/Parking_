"""PA01 public-only checks. Python standard library. Never opens the private archive."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PUB = ROOT/"reports"/"persistence-audit"
SUMS = PUB/"sha256sums.txt"
MEDIA = {"PA01.mp4","PA01.png","index.html","metrics.json","README.md",
         "journal.md","validation.md",".gitattributes"}


def safe(data):
    if isinstance(data,dict):
        for k,v in data.items():
            assert re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,50}",k), k
            assert k.lower() not in {"key","sample","location","filename","file","xyxy","coords","boxes",
                                     "url","video","photo","frame","timestamp","raw","id","name","sha","image"}
            safe(v)
    elif isinstance(data,list):
        assert len(data)<=3
        for v in data:
            safe(v)
    else:
        assert type(data) in (int,bool,float) and math.isfinite(data), data


def counts(v):
    assert v["n"]==sum(v[k] for k in ("under","exact","over"))
    assert v["steps"]>=v["changed"]==sum(v[k] for k in ("sign","missed","reversed"))
    assert 0<=v["spurious"]<=v["steps"]-v["changed"]
    assert v["exact_change"]<=v["sign"]
    assert v["ae"]>=v["n"]-v["exact"]
    assert v["mae"]==round(v["ae"]/v["n"],6)


def boxes(v):
    assert v["n"]>=v["exact"]>=v["joint"]>=v["joint75"]>=0
    assert 0<=v["tp75"]<=v["tp"]<=min(v["pred"],v["truth"])
    assert v["ae"]>=abs(v["truth"]-v["pred"])
    assert v["mae"]==round(v["ae"]/v["n"],8)
    n = v["truth"]+v["pred"]
    assert round(2*v["tp"]/n,8)==v["f1"]
    assert round(2*v["tp75"]/n,8)==v["f175"]


def arithmetic(data):
    safe(data)
    assert set(data)=={"site","epfl","fresh","extension","audit","trace"}
    site = data["site"]
    for group,n in (("dev",30),("hold",94)):
        for a,row in site[group].items():
            v = row["pooled"]
            assert row["times"]==n and v["n"]==3*n and v["steps"]==3*(n-1)
            assert 0<=row["triple"]<=row["exact_sum"]<=n
            assert row["triple"]+row["total_only"]==row["exact_sum"]
            counts(v)
            for x in row["panels"]:
                counts(x)
            for k,val in v.items():
                if k!="mae":
                    assert sum(u[k] for u in row["panels"])==val
            assert row["triple"]-site[group]["R"]["triple"]==row["added_triples"]-row["lost_triples"]
    for a,row in site["points"].items():
        assert 0<=row["near12"]<=row["near20"]<=row["near30"]<=row["OCCUPIED"]==45
    for key,v in site["texture"].items():
        assert v["toggle"]+v["steady"]==93
        assert v["toggle_similar"]<=v["toggle"] and v["steady_similar"]<=v["steady"]
    q = site["review"]
    assert q["times"]==sum(q["strata"].values())==24 and q["panels"]==72
    assert all(x["n"]==72 and x["complete"]+x["blank"]<=72 for x in q["forms"])
    for s,n,changes in (("epfl",649,637),("fresh",432,360),("extension",180,150)):
        cur = data[s]
        assert cur["frames"]>=cur["labeled"]==n
        z = cur["scores"]
        for a,v in z.items():
            boxes(v)
            assert v["n"]==n and v["truth"]==z["R"]["truth"]
            t = cur["transitions"][a]
            assert t["n"]==changes==t["stationary"]+t["changed"]
            assert 0<=t["spurious"]<=t["stationary"] and 0<=t["correct_delta"]<=t["changed"]
            assert t["changed"]>=t["unchanged_prediction"]+t["reversed"]+t["correct_delta"]
            if s=="epfl":
                tri = cur["triples"][a]
                assert 0<=tri["joint"]<=tri["exact"]<=tri["n"]==1798
        if cur.get("per_source"):
            assert len(cur["per_source"])==3
            for arm in next(iter(cur["per_source"].values())):
                entries = [u[arm] for u in cur["per_source"].values()]
                for v in entries:
                    boxes(v)
                for k in ("pred","truth","tp","tp75","ae","joint","n","exact"):
                    assert sum(v[k] for v in entries)==z[arm][k]
        b = cur["additional" if s=="extension" else "w_additional"]
        assert 0<=b["direct"]<=b["gain"]<=b["n"]==z["W"]["pred"]-z["R"]["pred"]
        assert b["gain"]==z["W"]["tp"]-z["R"]["tp"]
        for key in ("intervals","w_intervals"):
            if key in cur:
                assert all(sorted(v)==v for v in cur[key]["delta"].values())
        if s!="extension":
            x = cur["changes"]
            assert z["T"]["pred"]==z["R"]["pred"]-x["deferred"]+x["held"]
            assert z["T"]["tp"]==z["R"]["tp"]-x["lost"]+x["gain"]
            assert x["credit"]+x["overlap_competition"]+x["no_match"]==x["held"]
            assert x["credit"]+x["reassigned"]==x["gain"]
            e = cur["exposure"]
            assert e["eligible"]==e["persistent"]+e["clear"]+e["ambiguous"]<=e["proposed"]
            assert sum(sum(v.values()) for v in data["trace"][s]["carried"].values())==x["held"]
    y = data["audit"]
    assert y["mismatches"]==0 and y["exclusivity"]["duplicates"]==0
    assert y["exclusivity"]["additions"]==612 and y["site"]["point_tests"]==1755
    assert sum(y[k]["sparse_tests"] for k in ("epfl","fresh","extension"))==28394
    assert [(site["hold"][k]["pooled"]["ae"],site["hold"][k]["triple"]) for k in ("R","T","W")]==[
        (172,6),(168,5),(170,6)]
    assert data["extension"]["additional"]["direct"]==56
    assert data["epfl"]["changes"]["no_match"]==32


def inventory():
    files = []
    for folder in (HERE,PUB):
        for path in folder.iterdir():
            if path.name=="__pycache__" or path==SUMS:
                continue
            assert path.is_file() and not path.is_symlink(),path.name
            if folder==PUB:
                assert path.name in MEDIA
            else:
                assert path.suffix in (".py",".md",".html") or path.name==".gitattributes"
            if path.suffix not in (".mp4",".png"):
                s = path.read_text(encoding="utf-8")
                assert not re.search(r"(?i)\b[a-z]:[\\/]+users[\\/]|gh[pousr]_[A-Za-z0-9]{20,}|BEGIN[ ].*PRIVATE KEY",s)
            files.append(path)
    assert {p.name for p in files if p.parent==PUB}==MEDIA
    return sorted(files,key=lambda p:p.relative_to(ROOT).as_posix())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true",help="regenerate manifest after deliberate edits only")
    args = cli.parse_args()
    arithmetic(json.loads((PUB/"metrics.json").read_bytes()))
    html = (PUB/"index.html").read_text(encoding="utf-8")
    assert "http:" not in html and "https:" not in html and "data:image" not in html
    assert (PUB/"PA01.png").read_bytes()[:8]==b"\x89PNG\r\n\x1a\n"
    assert (PUB/"PA01.mp4").read_bytes()[4:8]==b"ftyp"
    files = inventory()
    text = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
    if args.write:
        SUMS.write_text(text,encoding="utf8",newline="\n")
    assert SUMS.read_bytes()==text.encode()
    print("PA01 aggregate checks OK;",len(files),"public SHA-256 checks OK")


if __name__=="__main__":
    main()
