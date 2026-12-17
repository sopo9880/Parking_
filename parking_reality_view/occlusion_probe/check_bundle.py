"""Standalone OP01 arithmetic and artifact checks; Python standard library only."""
from pathlib import Path
from hashlib import sha256
import argparse
import math
import json
import re

if not __debug__:
    raise RuntimeError("Keep assertions enabled")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PUB = ROOT/"reports"/"occlusion-probe"
SUMS = PUB/"sha256sums.txt"
ARMS = ("U","B","H","All","Z","M","In","Out","P","Replace")


def safe(v):
    if isinstance(v,dict):
        assert all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,45}",k) for k in v)
        assert not {k.lower() for k in v}.intersection(
            {"filename","image","video","frame","key","pixel","x","y","xy","xyxy","raw","url","sha","timestamp"})
        for item in v.values():
            safe(item)
    elif isinstance(v,list):
        assert len(v)<=3
        for item in v:
            safe(item)
    else:
        assert type(v) in (int,bool,float) and math.isfinite(v)


def count_fields(v):
    assert v["n"]==v["exact"]+v["over"]+v["under"]
    assert v["ae"]>=v["over"]+v["under"]
    assert round(v["ae"]/v["n"],6)==v["mae"]
    assert v["changed"]==v["sign"]+v["missed"]+v["reversed"]
    assert 0<=v["spurious"]<=v["steps"]-v["changed"]


def progression(groups):
    for o in groups.values():
        assert 0<=o["accepted"]<=o["erased_owner"]<=o["sham"]<=o["mirror"]<=o["crop"]
        assert o["crop"]<=o["residual"]<=o["candidate"]<=o["n"]
    if groups:
        g = groups["total"]
        assert all(g[k] == sum(v[k] for n,v in groups.items() if n!="total") for k in g)


def annotated(group):
    assert group["frames"]>=group["labeled"]>=group["sources"]>0
    scores=group["scores"]
    assert set(scores)==set(ARMS)
    for v in scores.values():
        n = v["pred"]+v["truth"]
        assert 0<=v["tp75"]<=v["tp"]<=min(v["pred"],v["truth"])
        assert v["n"]==group["labeled"] and v["truth"]==scores["B"]["truth"]
        assert 0<=v["joint75"]<=v["joint"]<=v["exact"]<=v["n"]
        assert v["f1"]==round(2*v["tp"]/n,8) and v["f175"]==round(2*v["tp75"]/n,8)
        assert v["mae"]==round(v["ae"]/v["n"],8)
    assert scores["In"]["pred"] + scores["Out"]["pred"] == scores["B"]["pred"] + scores["P"]["pred"]
    assert scores["P"]["pred"]<=scores["M"]["pred"]<=scores["Z"]["pred"]<=scores["All"]["pred"]
    progression(group["offer_stages"])
    for arm,obs in group["evidence"].items():
        assert obs["n"] == scores[arm]["pred"]-scores["B"]["pred"]
        assert obs["n"] == obs["nested"] + obs["outside"]
        assert obs["n"] == sum(obs[k] for k in ("new","already_owned","no_box","competition"))
        assert obs["new"] == obs["new_nested"] + obs["new_outside"]
        assert obs["new"]+obs["reassigned"] == obs["joint_gain"] == scores[arm]["tp"]-scores["B"]["tp"]
        assert obs["originals_pair"]<=obs["images_with_pair"]<=obs["pair"]<=obs["new_nested"]
        assert obs["nested_unresolved"]+obs["pair"]==obs["nested"]
        assert obs["same_target"]<=obs["already_owned"]


def verify_metrics(z):
    safe(z)
    assert len(z)==9
    for key,v in z["concentration"].items():
        obs=v["counts"]
        assert obs["count_help"]+obs["count_harm"]==obs["n"]
        assert obs["ae"]==214-obs["count_help"]+obs["count_harm"]
        assert all(t["peak"]<=obs["n"] for t in v["peaks"].values())
        probe=v["full_frame"]
        assert probe["covered"]+probe["inactive"]==94
        assert probe["pair_on"]+probe["pair_off"]==probe["pair"]
        assert probe["pair_min"]<=probe["pair"]<=probe["pair_max"]
        assert obs["ae"]+probe["forced_harm"]-probe["forced_help"]==probe["forced_peak_ae"]
        assert probe["forced_adjustments"]==probe["forced_help"]+probe["forced_harm"]
    f=z["field"]
    for level,nt in (("dev",30),("hold",94)):
        assert set(f[level])==set(ARMS)|{"Bias"}
        for v in f[level].values():
            assert v["times"]==nt and v["pooled"]["n"]==nt*3
            assert v["triple"]+v["total_only"]==v["exact_sum"]<=nt
            for row in [*v["panels"],v["pooled"]]:
                count_fields(row)
            for k in ("n","ae","exact","steps","spurious","sign","changed","delta_ae"):
                assert sum(c[k] for c in v["panels"])==v["pooled"][k]
    assert [f["hold"][a]["pooled"]["ae"] for a in ("U","B","H")]==[217,214,172]
    assert f["hold"]["P"]["pooled"]["changed"]==16 and f["hold"]["P"]["pooled"]["steps"]==279
    assert f["points"]["H"]["near20"]==39 and f["all_H"]["n"]==90 and f["hold_H"]["n"]==42
    for v in f["rolls"].values():
        assert v["strictly_won"]+v["lost"]+v["tied"]==v["n"]==93
    for g in [f["all_candidates"],f["hold_candidates"],*f["panel_candidates"]]:
        progression(g)
    for name,groups in (("epfl",z["epfl"]),("noise",z["noise"]),("static",z["static"]),
                        ("transfer",z["transfer"]["parts"])):
        for g in groups.values():
            annotated(g)
        a = z["audits"][name]
        assert a["frames"] == sum(g["labeled"] for g in groups.values())
        assert a["comparison_cells"]==a["frames"]*20 and a["sparse_calls"]<=a["comparison_cells"]
        assert a["discrepancies"]==0
    assert z["audits"]["field"]["discrepancies"]==0
    assert all(p["interval"]["units"]==12 for p in z["transfer"]["parts"].values())
    assert z["transfer"]["shared"]==0 and z["transfer"]["prior"]==1584 and z["transfer"]["frames"]==144
    assert all(r["n"]==108 for r in z["transfer"]["transitions"].values())
    assert z["epfl"]["epfl"]["triples"]["P"]["n"]==1798
    assert z["noise"]["case"]["evidence"]["All"]["n"]==307
    offered=0
    for k,v in z["sensitivity"].items():
        t=v["total"]
        assert t["lost"]+t["gained"]==t["p_changes"] and t["inputs"]==4*t["offers"]
        assert all(sum(i[x] for i in v["groups"].values())==t[x] for x in t)
        offered+=t["offers"]
    assert offered==5306
    p,h=[f["hold"][m] for m in ("P","H")]
    g=z["decision"]
    pairs=sum(z["static"][k+"_rest"]["evidence"]["P"]["originals_pair"] for k in ("cnr","ndis"))
    assert g["distinct_photos"]==pairs
    gates=dict(error=p["pooled"]["ae"] < h["pooled"]["ae"],
               false_changes=p["pooled"]["spurious"] <= h["pooled"]["spurious"],
               simultaneous=p["triple"]>=h["triple"], new_point=f["points"]["P"]["gain_H"]>0,
               no_point_loss=f["points"]["P"]["loss_H"]==0,two_distinct_photos=pairs>=2)
    for name,entry in (("epfl",z["epfl"]["epfl"]),("cnr",z["static"]["cnr_rest"]),
                       ("ndis",z["static"]["ndis_rest"])):
        b,a=[entry["scores"][m] for m in ("B","P")]
        gates[name+"_error"]=a["ae"]<=b["ae"]
        gates[name+"_f1"]=a["tp"]*(b["pred"]+b["truth"])>=b["tp"]*(a["pred"]+a["truth"])
    assert g["tests"]==gates and g["passed"]==all(gates.values())


def bundle():
    out=[]
    for folder in (HERE,PUB):
        for file in folder.iterdir():
            if file==SUMS or file.name=="__pycache__":
                continue
            assert file.is_file() and not file.is_symlink()
            assert file.suffix in (".md",".html",".png",".mp4",".py",".json") or file.name==".gitattributes"
            path=file.relative_to(ROOT).as_posix()
            digest=sha256(file.read_bytes()).hexdigest()
            out.append(f"{digest}  {path}")
    return "\n".join(sorted(out,key=lambda x:x[66:]))+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    data=json.loads((PUB/"metrics.json").read_bytes())
    verify_metrics(data)
    from demo import html
    assert (PUB/"index.html").read_bytes()==html().encode()
    want=bundle()
    if args.write:
        SUMS.write_text(want,encoding="utf8",newline="\n")
    assert SUMS.read_bytes()==want.encode()
    print("OP01 verification OK | files:",len(want.splitlines()),"| research candidate:","PASS" if data["decision"]["passed"] else "HOLD")
