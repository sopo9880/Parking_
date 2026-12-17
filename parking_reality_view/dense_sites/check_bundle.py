"""Public DS01 audit. No model, image, private packets or write access needed by default."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from cards_ds import html
from cross_math import summarize
from judge import blocks, decisions, learn, metrics
from render_ds import HEIGHT, WIDTH, SECONDS, SIZES, STORY
from tables_ds import SRC, REPORT, tables

ROOT = SRC.parent
ARCHIVE = ROOT / "reports" / "link-evidence"
MANIFEST = REPORT / "sha256sums.txt"
CODE = set("""
.gitattributes README.md PROTOCOL_ko.md CROSSOVER_ko.md COMPANION_ko.md
data_ds.py train_ds.py pyramid.py predict_ds.py run_ds.py evaluate_ds.py layer.py
judge.py audit_ds.py odd_ds.py cross_ds.py cross_math.py cross_score.py review_ds.py
continuity.py companion.py cards_ds.py exhibit.template render_ds.py tables_ds.py
check_bundle.py test_ds.py test_model.py test_companion.py test_public.py
""".split())
JSON_NAMES = set("""split fit-D fit-R dev-seal calibration test-seal counts audit results
odd cross-seal cross-counts crossover runs adapter w-seal companion screen""".split())
DOC = set(""".gitattributes inventory.md README.md validation.md journal.md tables.md
DS01.png DS01.mp4 index.html""".split()) | {n+".json" for n in JSON_NAMES}
HEX = re.compile("[0-9a-f]{64}")
ROOT_REV = "4dfba479725e536efe6451279473faea1a57506c"


def need(ok, label):
    if not ok:
        raise ValueError(label)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check_close(x, y, note):
    if isinstance(x, float) and isinstance(y, (float, int)):
        need(math.isclose(x, y, rel_tol=1.e-12, abs_tol=1.e-14), note)
    elif isinstance(x, dict):
        need(isinstance(y, dict) and x.keys() == y.keys(), note)
        for k in x:
            check_close(x[k], y[k], note + "/" + k)
    elif isinstance(x, list):
        need(isinstance(y, list) and len(x) == len(y), note)
        for a,b in zip(x,y):
            check_close(a,b,note)
    else:
        need(type(x) is type(y) and x == y, note)


def inventory():
    paths = []
    for folder, expected in ((SRC,CODE),(REPORT,DOC)):
        names = {p.name for p in folder.iterdir() if p not in
                 (MANIFEST, SRC/"__pycache__")}
        need(names == expected, "inventory: " + repr(names ^ expected))
        for name in sorted(names):
            p = folder/name
            need(p.is_file() and not p.is_symlink() and p.resolve().parent == folder, name)
            paths.append(p)
            if name in ("DS01.mp4","DS01.png"):
                continue
            raw=p.read_bytes()
            need(b"\r" not in raw and raw.endswith(b"\n") and b"\0" not in raw, name+" encoding")
            txt=raw.decode("utf8")
            if name.endswith(".md"):
                for link in re.findall(r"\]\(([^)\s]+)\)",txt):
                    if link.startswith(("https://","#")):
                        continue
                    dst=(folder/link.split("#")[0]).resolve()
                    need(dst.is_relative_to(ROOT) and (dst.exists() or dst==MANIFEST), link)
    return sorted(paths,key=lambda p:p.relative_to(ROOT).as_posix())


def checksums(paths):
    return "".join(digest(p)+"  "+p.relative_to(ROOT).as_posix()+"\n" for p in paths).encode("ascii")


def validate_public(v):
    if isinstance(v,dict):
        for k,child in v.items():
            need(k not in ("uid","pixel","xyxy","bbox","id","path","sec","day","camera_id",
                           "track_id","raw_image","image_id","predictions_by_image"), "row-level field: "+k)
            if k in ("code","extra_code"):
                for n,h in child.items():
                    need(n in CODE and digest(SRC/n)==h, "code hash: "+n)
            validate_public(child)
    elif isinstance(v,list):
        need(len(v) <= 50,"unexpected array")
        for child in v:
            validate_public(child)
    elif isinstance(v,str):
        need(not re.search(r"(?:[A-Za-z]:[\\/]|https?://|\.(?:jpg|jpeg|png|mp4|pt|pth)\b)",v,re.I),
             "unexpected path in public summary")
    elif isinstance(v,float):
        need(math.isfinite(v),"not finite")


def verify_seals(a):
    def h(name):
        return digest(REPORT/(name+".json"))
    split=a["split"]
    need(split["base"] == ROOT_REV and split["n"]==4504 and
         sum(t["frames"] for t in split["counts"].values())==4504, "input revision")
    need(sorted(split["no_overlap"])==["pixel","sha","uid"],"disjoint keys")
    for n,s in split["prior"].items():
        need(Path(n).name==n and n.endswith(".json") and digest(ARCHIVE/n)==s,"prior seal: "+n)
    for k in "DR":
        row=a["fit-"+k]
        need(row["arm"]==k and row["split"]==h("split") and row["init"]==split["init"],"fit "+k)
        need([row[i] for i in ("seed","steps","batch","params")]==[731729,2400,12,11423493],"budget")
        need(HEX.fullmatch(row["weights"]),"model seal")
    for name in ("dev-seal","test-seal"):
        seal=a[name]
        rec=seal["recipe"]
        need(rec["fit"]=={k:h("fit-"+k) for k in "DR"} and rec["split"]==h("split"),name)
        need(sum(q["images"] for q in seal["groups"].values())==seal["images"],"prediction count")
    need(a["dev-seal"]["images"]==228 and a["test-seal"]["images"]==2013,"input sizes")
    need(a["calibration"]["dev"]==h("dev-seal") and a["test-seal"]["recipe"]["dev"]==h("calibration"),
         "development predates evaluation")
    for k,grid in a["calibration"]["grids"].items():
        need([x["cut"] for x in grid]==[i/20 for i in range(1,19)],"cut grid")
        need(learn(grid)==a["calibration"]["chosen"][k] and
             a["counts"]["cuts"][k]==learn(grid)["cut"],"cut "+k)
    need(a["counts"]["seal"]==a["adapter"]["seal"]==h("test-seal"),"primary seal")
    for name in ("audit","results","runs"):
        need(a[name]["counts"]==h("counts"),name+" source")
    odd=a["odd"]
    need(odd["control"]==h("fit-D") and odd["split"]["parent"]==h("split"),"training control")
    need(odd["draws_agree"] and odd["split"]["selected"]==731 and odd["split"]["pool"]==928,"swapped views")
    for k in ("samples","seed","steps","batch","params","init","code"):
        need(odd["run"][k]==a["fit-D"][k],"swapped control: "+k)
    need(odd["run"]["used"]["pk"]==a["fit-D"]["used"]["pk"],"changed common inputs")
    cond=a["cross-seal"]["conditions"]
    need(cond["odd"]==h("odd") and cond["parent"]==h("counts") and cond["source"]==h("test-seal"),
         "crossover inputs")
    need(a["cross-counts"]["seal"]==h("cross-seal") and a["crossover"]["source"]==h("cross-counts"),
         "crossover counts")
    need(a["w-seal"]["parent"]==h("odd") and a["w-seal"]["cross"]==h("cross-counts")
         and a["companion"]["seal"]==h("w-seal"),"reserved arm seals")


def check_row(t):
    need(len(t)==48 and all(type(x) is int and x>=0 for x in t.values()),"count domain")
    need(t["neither"]==t["hit"]+t["detached"]+t["only"]+t["none"]<=t["same"],"opportunities")
    need(t["pred"]==t["hit"]+t["different"]+t["unassigned"],"predicted links")
    need(t["unassigned"]==t["one_unassigned"]+t["both_unassigned"],"missing ends")
    need(t["added"]==t["added_ok"]+t["off"]+t["far"]+t["repeat"]+t["competition"],"new matches")
    need(t["correct"]+t["added_ok"]<=t["gt"] and t["tiny_hit"]<=t["tiny_neither"]<=t["neither"],
         "overcount")
    for d in ("in_","out_"):
        need(t[d+"b_tp"]+t[d+"gained"]==t[d+"d_tp"]+t[d+"lost"],"changes")
        for kind in ("b_","d_"):
            need(t[d+kind+"tp"]<=min(t[d+"gt"],t[d+kind+"pred"]),"change bounds")


def check_group(tab):
    common=None
    for k,rows in tab.items():
        t=rows["total"]
        check_row(t)
        for sub in (rows["days"],rows["cameras"].values()):
            total=Counter()
            for x in sub:
                check_row(x)
                total.update(x)
            need(dict(total)==t,"day/camera sum: "+k)
        locked=tuple(t[n] for n in ("frames","pairs","correct","obs","neither","gt","same",
                 "tiny_neither","in_b_tp","out_b_tp","in_gt","out_gt","in_b_pred","out_b_pred"))
        need(common is None or common==locked,"baseline drift")
        common=locked


def check_companion(obj):
    arms=obj["data"]
    check_group(arms)
    need(set(arms)==set("DHOMN"),"reserved arms")
    def values(a):
        return metrics(arms[a]["total"])["link"]
    for key,p in (("M","D"),("N","O")):
        z=values(key)
        days=arms[key]["days"]
        result=obj["decisions"][key]
        overlap=obj["overlap"][key]
        need(overlap["both"]+overlap["either"]==values(p)["hit"]+values("H")["hit"] and
             overlap["kept"]+overlap["new"]==z["hit"] and
             overlap["lost"]+overlap["kept"]==overlap["either"],"overlap reconciliation")
        for k in ("hit","pred"):
            listing=obj["sources"][key]
            need(sum(listing[k+"_"+tail] for tail in ("first","H","mixed"))==arms[key]["total"][k],
                 "joint origin")
        gains=[]
        for other in (p,"H"):
            change=z["f1"]-values(other)["f1"]
            gains.append(change)
            differences=[]
            for one,two in zip(days,arms[other]["days"],strict=True):
                f=metrics(one)["link"]["f1"]
                g=metrics(two)["link"]["f1"]
                differences.append(None if None in (f,g) else f-g)
            check_close(dict(f1=change,days=differences),result["gains"][other],"reserved daily differences")
        for field in ("enough","safe"):
            count=sum(metrics(t)[d][field] for t in arms[key]["cameras"].values() for d in ("in","out"))
            need(count==result[field],"reserved risk")
        need(result["passed"]==(z["possible"]>=100 and z["precision"]>=.70 and min(gains)>=.03),
             "reserved decision")


def verify_math(a,full):
    original=a["counts"]["data"]
    need(set(original)==set("VSU"),"main tasks")
    for group,rows in original.items():
        check_group(rows)
        size=a["split"]["counts"][group]
        need(set(rows)==set("HRD") and len(rows["D"]["days"])==size["days"],"main structure")
        for key,row in rows.items():
            t=row["total"]
            need(t["frames"]==size["frames"] and t["pairs"]+t["skip"]==size["pairs"],"excluded pairs")
            if key=="R":  # only D and H were traced for persistence
                continue
            stats=a["runs"]["data"][group][key]
            need(sum(stats["stages"].values())==2*t["neither"],"endpoints")
            need(stats["stages"]["hit"]==2*(t["hit"]+t["detached"])+t["only"],"detected endpoints")
            need(stats["links"]["valid"]["links"]==t["hit"] and
                 stats["links"]["invalid"]["links"]==t["pred"]-t["hit"],"link runs")
            for typ in ("valid","invalid"):
                cams=stats["by_camera"].values()
                for k,n in stats["links"][typ].items():
                    reduce=max if k=="longest" else sum
                    need(reduce(v[typ][k] for v in cams)==n,"camera run totals")
            day=stats["days"]
            need(day["medium_total"]+day["small"]==day["cells"] and
                 day["any_fail"]+day["both_ok"]==day["cells"],"daily risks")
    intervals={k:blocks(original[k]) for k in ("V","S")} if full else a["results"]["intervals"]
    check_close(dict(counts=digest(REPORT/"counts.json"),**decisions(original,intervals)),
                a["results"],"primary math")
    x=a["cross-counts"]["data"]
    check_group(x)
    for k,tag,arm in (("seen","S","D"),("held","V","D"),("H","S","H"),("H","V","H")):
        need(all(x[k]["cameras"][c]==v for c,v in original[tag][arm]["cameras"].items()),
             "reused camera counts")
    check_close({k:metrics(z["total"]) for k,z in x.items()},a["crossover"]["metrics"],"crossover metrics")
    expect=summarize(x,bootstrap=full)
    for k,entry in expect.items():
        ref=a["crossover"]["effects"][k].copy()
        if not full:
            ref.pop("ci")
        check_close(entry,ref,"crossover effects")
        first,other=k.split("-")
        for level,target in (("all","hit"),("tiny","tiny_hit")):
            delta=a["cross-counts"]["swaps"][k][level]
            need(delta["retained"]+delta["gained"]==x[first]["total"][target] and
                 delta["retained"]+delta["lost"]==x[other]["total"][target],"paired hits")
    check_companion(a["companion"])
    audit=a["audit"],a["cross-counts"]["audit"],a["companion"]
    need(all(t["discrepancies"]==0 for t in audit),"raw replay discrepancy")
    fields=[t["replay"]["fields"] for t in audit[:2]]+[audit[-1]["audit"]["fields"]]
    groups=a["adapter"]["groups"].values()
    need(fields==[5040,7440,2160] and sum(g["old_anchors"]+g["now_anchors"] for g in groups)==696
         and sum(g["pairs"] for g in groups)==20 and not a["adapter"]["mismatch"],"verification coverage")


def verify_tables(a):
    def lines(filename):
        tab=(REPORT/filename).read_text(encoding="utf8")
        return [line for line in tab.splitlines() if line.startswith("|")]
    def expect(rows,*cols):
        suffix="|"+"|".join(str(x) for x in cols)+"|"
        need(any(line.endswith(suffix) for line in rows),"report: "+suffix)
    def rate(n):
        return f"{n:.2%}"
    def sums(t,field):
        return t["in_"+field]+t["out_"+field]
    docs=lines("README.md")
    audit=lines("validation.md")
    aggregate=Counter()
    for k,p in a["results"]["metrics"].items():
        q=p["D"]["link"]
        expect(docs,f'{q["possible"]:,}',f'{q["hit"]:,} / {q["predicted"]:,}',
               rate(q["precision"]),rate(q["recall"]),rate(q["f1"]),
               rate(p["H"]["link"]["f1"]),rate(p["R"]["link"]["f1"]))
        t=a["counts"]["data"][k]["D"]["total"]
        z=a["runs"]["data"][k]["D"]["days"]
        values=Counter({f:sums(t,f) for f in ("gt","b_tp","d_tp","gained","lost","b_pred","d_pred")})
        values.update(miss=z["medium_fail"],enough=z["medium_total"])
        aggregate.update(values)
        def audit_row(label,v):
            expect(audit,label,*(f"{v[field]:,}" for field in ("gt","b_tp","d_tp","gained","lost")),
                   f'{v["b_pred"]-v["b_tp"]:,} → {v["d_pred"]-v["d_tp"]:,}',
                   f'{v["miss"]} / {v["enough"]}')
        audit_row(k,values)
    audit_row("합계",aggregate)
    for k,p in a["cross-counts"]["data"].items():
        row=p["total"]
        expect(docs,f'{row["hit"]:,} / {row["pred"]:,}',rate(metrics(row)["link"]["f1"]),
               f'{row["tiny_hit"]:,} / {row["tiny_neither"]:,}',
               f'{row["hit"]-row["tiny_hit"]:,} / {row["neither"]-row["tiny_neither"]:,}')
    for k,z in a["companion"]["data"].items():
        q=metrics(z["total"])["link"]
        safe=sum(metrics(row)[d]["safe"] for row in z["cameras"].values() for d in ("in","out"))
        expect(audit,f'{q["hit"]} / {q["predicted"]}',rate(q["precision"]),rate(q["recall"]),
               rate(q["f1"])," · ".join(f'{t["hit"]}/{t["pred"]}' for t in z["days"]),f"{safe} / 10")


def verify_media(log):
    need(tables()==(REPORT/"tables.md").read_bytes(),"stale tables")
    page=html()
    need((REPORT/"index.html").read_bytes()==page and b"@@PAGES@@" not in page,"stale exhibit")
    need(not re.search(rb"https?://|file://|(?:fetch|eval)\(|data:image|<iframe|<img\b",page,re.I),
         "nonlocal asset")
    png=(REPORT/"DS01.png").read_bytes()
    need(png.startswith(b"\x89PNG\r\n\x1a\n") and int.from_bytes(png[16:20],"big")==WIDTH
         and int.from_bytes(png[20:24],"big")==HEIGHT, "poster geometry")
    need((REPORT/"DS01.mp4").read_bytes()[4:8]==b"ftyp","MP4")
    need(log["sizes"]==[list(v) for v in SIZES] and log["states"]==len(SIZES)*len(STORY)==114 and
         sum(log["choices"])==len(STORY) and not log["errors"] and not log["network"]
         and log["keyboard"] and log["slider"],"layout audit")
    need(log["video"]==dict(width=WIDTH,height=HEIGHT,codec="h264",fps=30,frames=30*SECONDS,
                            seconds=SECONDS,cuts=len(STORY),audio=False),"video audit")


def verify(full=False,write=False):
    paths=inventory()
    hashes=checksums(paths)
    if not write:
        need(not MANIFEST.is_symlink() and MANIFEST.read_bytes()==hashes,"checksum list")
    a={name:json.loads((REPORT/(name+".json")).read_bytes()) for name in JSON_NAMES}
    validate_public(a)
    verify_seals(a)
    verify_math(a,full)
    verify_media(a["screen"])
    verify_tables(a)
    if write:
        need(full,"--write requires --math")
        with MANIFEST.open("xb") as f:
            f.write(hashes)
    print(f"DS01: {len(paths)} files + manifest, 19 conditions, 14640 replay fields, "
          f"bootstrap={'recalculated' if full else 'stored'}, OK")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--math",action="store_true",help="recompute day intervals with NumPy")
    p.add_argument("--write",action="store_true",help="create a new manifest, refuse to overwrite")
    flags=p.parse_args()
    verify(flags.math,flags.write)
