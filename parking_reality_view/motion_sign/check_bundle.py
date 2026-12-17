"""Portable public check. Run Python 3.12 -B -S: no model, image or network necessary."""
import argparse, json, math, re, sys
from pathlib import Path
from sources import HERE, REPORT, digest, read, name, DOI
from judge import TEST, DEV, assess
from scale_math import summarize
from tables import text
from show import html
from render import SIZES, STORY, SEC

ROOT=HERE.parent
MANIFEST=REPORT/"sha256sums.txt"
SOURCE=set("""
.gitattributes FREEZE_ko.md PROTOCOL_ko.md README.md UNITS_ko.md adapter.py audit.py blind.py
check_bundle.py corpus.py dev.py evaluate.py judge.py measure.py motion.py player.template post.py
render.py scale_math.py show.py sources.py tables.py test_ms.py test_units.py toy.py units.py units_eval.py
""".split())
ART=set("""
.gitattributes MS01.mp4 MS01.png README.md index.html tables.md validation.md journal.md inventory.md
audit.json post.json dates.json dev-counts.json dev-results.json dev-seal.json inputs.json
scale-counts.json scale-results.json scale-seal.json scale-site.json screen.json test-counts.json
test-results.json test-seal.json toy.json transfer.json
""".split())
H=re.compile("[a-f0-9]{64}")


def require(ok,note):
    if not ok:
        raise ValueError(note)


def same(first,second,note):
    if isinstance(first,float):
        require(math.isclose(first,second,abs_tol=1e-12,rel_tol=1e-12),note)
    elif isinstance(first,list):
        require(len(first)==len(second),note+" count")
        for a,b in zip(first,second,strict=True):
            same(a,b,note)
    elif isinstance(first,dict):
        require(first.keys()==second.keys(),note+" keys")
        for k in first:
            same(first[k],second[k],note+"/"+k)
    else:
        require(first==second,note)


def inventory():
    items=[]
    for folder,expected in [(HERE,SOURCE),(REPORT,ART)]:
        names={p.name for p in folder.iterdir() if p!=MANIFEST and p.name!="__pycache__"}
        require(names==expected,("inventory",folder.name,names^expected))
        for key in names:
            path=folder/key
            require(path.is_file() and not path.is_symlink(),"unexpected file mode")
            items.append(path)
    return sorted(items,key=lambda v:v.relative_to(ROOT).as_posix())


def get(key):
    return read(REPORT/(key+".json"))


def pins():
    d=get("dates")
    allfiles=get("inputs")
    require(d["doi"]==allfiles["doi"]==DOI,"doi")
    require(allfiles["license"]==d["license"]=="CC0-1.0","source license")
    raw={u["file"]:u for u in allfiles["files"]}
    dates={u["file"]:u["date"] for u in d["files"]}
    require(len(raw)==len(allfiles["files"])==80 and len(dates)==30,"source count")
    for book in (d,allfiles):
        require(book["bytes"]==sum(u["bytes"] for u in book["files"]),"source length")
        require(len({q["sha256"] for q in book["files"]})==len(book["files"]),"duplicate file hash")
    for label,nums in [("dev",DEV),("test",TEST),("scale",TEST)]:
        z=get(label+"-seal")
        rows=get(label+"-counts")
        require(set(z["records"])==set(rows)==set(map(str,nums)),"scene selection")
        for file,h in z["code"].items():
            require(file in SOURCE and digest(HERE/file)==h,"code "+file)
        for number in nums:
            sid=str(number)
            require(dates[name(number,"scene")]==("2020-06-20" if label=="dev" else "2020-08-08"),"date")
            item=z["records"][sid]
            require(item["pins"]=={name(number,k):raw[name(number,k)]["sha256"]
                    for k in ["agents","frames","scene","instances","obstacles"]},"raw pins")
            needed={"N","S","Q","K"} if label=="dev" else ({"N","B","C","S","Q","K"} if label=="test"
                                                         else {"NZ","NH","ND","NL","BZ","CZ","SZ"})
            require(needed==set(rows[sid])==set(item["arms"]),"conditions")
            for a,data in item["arms"].items():
                require(H.fullmatch(data["input"]) and H.fullmatch(data["output"]),"array hash")
                y=rows[sid][a]
                if label!="scale":
                    require(data["oracle_links"]==(a in ("K","Q")),"oracle boundary")
                    require(set(data["methods"])==set(y["findings"]),"methods")
                    require(data["observations"]==y["observations"],"trial size")
                else:
                    require(set(y["findings"])=={"M","T"},"nonprimary")
                    require(data["observed"]==y["observations"],"size")
                require(y["covered"]==y["rev"]+y["fwd"]+y["static"]+y["uncertain"],"label classes")
                require(y["links"]+y["tracks"]==y["observations"],"link partition")
                require(0<=y["switches"]<=y["links"] and y["observations"]<=y["covered"],"association")
                for m,g in y["findings"].items():
                    require(0<=g["strict_hits"]<=g["hit"]<=min(y["n"],g["pred"]),"episode counts")
                    require(g["hit"]+sum(g["fp_class"].values())==g["pred"],"FP attribution")
                    require(sum(g["lag_hist"].values())==g["hit"],"start lag")
                    require(5*g["pred"]<=g["in_episodes"]<=sum(g["samples"].values()),"min size")
                    require(g["samples"]["hit"]+g["false_forward"]+g["withheld"]+g["suppressed"]
                            +g["missed_observations"]==y["rev"],"reference decomposition")
                    require(g["withheld"]<=g["unknown"]<=y["observations"],"abstention")
                    for field in ("by_source","duration","history"):
                        require([sum(v[j] for v in g[field].values()) for j in range(2)]==[y["n"],g["hit"]],
                                "strata")


def validate_public(data):
    if isinstance(data,dict):
        for key,v in data.items():
            require(key not in {"frame_token","instance_token","agent_token","size_px","plate","heading",
                            "coords","coordinates","raw_frames","boxes","track_id","vehicle_id","frame_id"},
                            "row-like key "+key)
            validate_public(v)
    if isinstance(data,list):
        for v in data:
            validate_public(v)


def verify(create=False,quick=False):
    files=inventory()
    sums="".join(f"{digest(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
    if not create:
        require(MANIFEST.read_bytes()==sums.encode("ascii"),"SHA-256")
    for p in files:
        if p.suffix==".json":
            validate_public(read(p))
        if p.suffix in (".py",".md",".template",".html",".json"):
            require(b"\r" not in p.read_bytes(),str(p)+" non-LF")
        if p.suffix==".md":
            for url in re.findall(r"\]\(([^)\s]+)\)",p.read_text("utf-8")):
                if url.startswith(("https://","#")):
                    continue
                rel=(p.parent/url.split("#")[0]).resolve()
                require(rel.is_relative_to(ROOT),"outside project")
                if rel.is_relative_to(HERE) or rel.is_relative_to(REPORT):
                    require(rel.is_file() or rel==MANIFEST,"missing link: "+url)
    pins()
    dev,test,scale=map(get,["dev-counts","test-counts","scale-counts"])
    for i in test:
        for label,arm in scale[i].items():
            raw=test[i][label[0]]
            for k in ("n","observations","covered","rev","fwd","cars","obstacles","frames"):
                require(raw[k]==arm[k],"different scale opportunity")
        require(test[i]["K"]["observations"]==test[i]["N"]["observations"],"K/N mismatch")
        require(test[i]["Q"]["observations"]==test[i]["Q"]["covered"],"Q incomplete")
    if not quick:
        same(assess(test),get("test-results"),"test recalculation")
        same(assess(dev),get("dev-results"),"dev recalculation")
        same(summarize(test,scale,get("scale-seal"),get("scale-site")),get("scale-results"),"scale")
    audit=get("audit")
    require(audit["discrepancies"]==0 and audit["result"]=="verified","private audit")
    for label,r in [("dev",dev),("test",test)]:
        merged=[arm for item in r.values() for arm in item.values()]
        if label=="test":
            merged+=[arm for item in scale.values() for arm in item.values()]
        a=audit[label]
        require((a["streams"],a["scored_arms"])==(len(merged),sum(len(v["findings"]) for v in merged)),"audit count")
        require(a["reference_episodes"]==sum(s["N"]["n"] for s in r.values()),"reference episodes")
        require(a["vehicle_frames"]==sum(s["N"]["covered"] for s in r.values()),"frame audit")
    diagnosis=get("post")
    require(diagnosis["post_hoc"] is True,"exploratory")
    a=diagnosis["identity_changes"]
    primary=get("test-results")["pooled"]["N"]
    require(0<=a["same_static_centers"]<=a["both_static"] and
            a["both_static"]+a["one_or_more_mobile_sources"]==primary["M"]["switches"],"links")
    for m in ("M","T"):
        d=diagnosis["errors"][m]
        v=primary[m]
        require(sum(d["miss"].values())==v["miss"] and sum(d["extra"].values())==v["fp"],"diagnosis")
        require(sum(d["ambiguous"].values())==v["samples"]["ambiguous"],"ambiguity")
        require(d["extra"]["no_reverse"]==
                v["fp_class"]["forward"]+sum(d["extras_no_reverse_or_forward"].values()),"FP classes")
    field=get("transfer")
    require(field["ground_truth"] is None and field["unique_count"] is None and field["joined"] is False,
            "site claims")
    require(get("scale-site")["raw"]==field["streams"]["center"]["proposed"],"different site replay")
    ui=get("screen")
    require(ui["states"]==len(SIZES)*len(STORY) and ui["errors"]==ui["network"]==0,"screens")
    require(ui["video"]["frames"]==30*SEC and ui["video"]["decoded"],"movie")
    require((REPORT/"tables.md").read_text("utf-8")==text(),"generated tables")
    require((REPORT/"index.html").read_text("utf-8")==html(),"generated player")
    if create:
        MANIFEST.write_bytes(sums.encode("ascii"))
    print("MS01 verified",len(files),"hashed files;",audit["test"]["streams"],"evaluation streams;",
          audit["test"]["scored_arms"],"scored outputs; primary pass:",get("test-results")["passed"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true",help="creator only, refresh checksums")
    parser.add_argument("--quick",action="store_true",help="skip repeated bootstrap calculations")
    a=parser.parse_args()
    verify(a.write,a.quick)
