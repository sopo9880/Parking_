"""Offline public replay. Python 3.12 -B -S; no annotations or installed packages needed."""
import argparse, re, math, sys
from data_lm import HERE, REPORT, digest, read, name, BASE, OLD, DEV, TEST, UPSTREAM, sources
from decision import GROUPS, MAPS, MAIN, all_results
from report_lm import text
from exhibit import html
from render_lm import SIZES, STORY, SEC

ROOT=HERE.parent
MANIFEST=REPORT/"sha256sums.txt"
SOURCE=set("""
.gitattributes FREEZE_ko.md PROTOCOL_ko.md README.md audit_lm.py check_bundle.py data_lm.py decision.py
demo_lm.py exhibit.py metric.py metric.template predict_lm.py render_lm.py report_lm.py scene_lm.py
score_lm.py sensitivity_lm.py DIAGNOSTIC_ko.md test_lm.py test_sensitivity.py limits_lm.py
""".split())
ART=set("""
.gitattributes LM01.mp4 LM01.png README.md audit.json demo.json dev-counts.json dev-results.json
dev-seal.json development.md index.html inputs.json inventory.md journal.md screen.json tables.md
test-counts.json test-results.json test-seal.json sensitivity.json limits.json validation.md
""".split())
H=re.compile("[a-f0-9]{64}")
FROZEN=("PROTOCOL_ko.md","FREEZE_ko.md","data_lm.py","scene_lm.py","metric.py",
         "predict_lm.py","score_lm.py","decision.py","audit_lm.py")
SIGN={m+"_"+k for m in ("raw","Z","S","A","P","G") for k in ("T","M","T8")}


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


def sources_and_pins():
    info=get("inputs")
    require(info["doi"]==sources.DOI and info["source"]==sources.API,"upstream")
    require(info["license"]=="CC0-1.0","license")
    raw={u["file"]:u for u in info["files"]}
    require(len(raw)==len(info["files"])==50,"file count")
    require(len({s["sha256"] for s in raw.values()})==50,"duplicate content")
    require(sum(s["bytes"] for s in raw.values())==info["bytes"],"source length")
    for s in raw.values():
        require(s["bytes"]>0 and H.fullmatch(s["sha256"]) and re.fullmatch("[a-f0-9]{32}",s["md5"]),
                "input digest")
    devfiles=read(ROOT/"reports"/"motion-sign"/"inputs.json")
    prior={row["file"]:row for row in devfiles["files"]}
    require(not (set(DEV)&set(TEST)),"date split")
    for stage,batch in [("dev",DEV),("test",TEST)]:
        seals=get(stage+"-seal")
        require(seals["base"]==BASE and seals["phase"]==stage,"stage")
        require(seals["code"]==dict(source={f:digest(HERE/f) for f in FROZEN},
                    prior={f:digest(OLD/f) for f in UPSTREAM+("audit.py",)}),"source lock")
        require(seals["maps"]==list(MAPS) and seals["methods"]==["T","M","T8"] and
                seals["motion"]==["raw","Z","S","A","P","G"],"frozen method set")
        require(set(seals["scenes"])==set(map(str,batch)),"scenes")
        for number in batch:
            scene=seals["scenes"][str(number)]
            require(raw[name(number,"scene")]["date"]==("2020-06-20" if stage=="dev" else "2020-08-08"),
                    "day split")
            expected={name(number,k):raw[name(number,k)]["sha256"]
                      for k in ("agents","frames","scene","instances","obstacles")}
            require(expected==scene["raw"],"raw pins")
            for key in expected:
                require((key in prior and prior[key]==raw[key]) if stage=="dev" else key not in prior,
                        "source overlap with earlier experimental inputs")


def geometry(view,seal):
    scope=view["scope"]
    require(0<=scope["tracks"]<=scope["eligible"]<=scope["opportunities"],"availability")
    require(set(view["distances"])==set(MAPS)==set(seal["accepted"]),"metric variants")
    require(seal["marks"]["few"]==5 and not seal["accepted"]["F"],"insufficient evidence")
    require(seal["marks"]["base"]==seal["marks"]["bias"]==seal["marks"]["severe"]
            ==seal["marks"]["scrambled"],"same shape draws")
    base=view["distances"]["P"]
    for key,m in view["distances"].items():
        require(set(m)==set(GROUPS),"distance strata")
        require(m["linked"]["n"]==scope["same"]<=m["new"]["n"]==scope["eligible"],"join")
        require(m["static"]["n"]==scope["static"],"stationary denominator")
        for k,cell in m.items():
            require(0<=cell["large"]<=cell["finite"]<=cell["n"]==base[k]["n"],"rate counts")
            if not seal["accepted"][key]:
                require(cell["finite"]==0,"unmapped")
            if k!="static":
                require(0<=cell["tight"]<=cell["hit"]<=cell["finite"]-cell["large"],"thresholds")
        for field in ("n","hit","tight","large","finite"):
            total=m["new"][field]
            require(total==sum(m[k][field] for k in ("near","medium","far"))
                    ==sum(m[k][field] for k in ("vertical","horizontal")),"strata")
            require(m["linked"][field]<=total,"linked subset")
        q=m["new"]
        freq=q["hist"]
        require(all(0<=int(a)<=200 and b>0 for a,b in freq.items()),"histogram range")
        require(sum(freq.values())==q["finite"],"histogram size")
        for i,keyname in [(20,"tight"),(40,"hit"),(100,"large")]:
            success=q[keyname] if i!=100 else q["finite"]-q[keyname]
            before=sum(n for j,n in freq.items() if int(j)<i)
            require(before<=success<=before+freq.get(str(i),0),"histogram and threshold")


def motion(view,seal):
    y=view["behavior"]
    require(set(y["methods"])==SIGN,"motion variants")
    require(y["links"]+y["tracks"]==y["observations"]==seal["points"],"link partition")
    require(0<=y["switches"]<=y["links"] and y["observations"]<=y["covered"],"association")
    for g in y["methods"].values():
        require(0<=g["strict_hits"]<=g["hit"]<=min(y["n"],g["pred"]),"episode counts")
        require(g["hit"]+sum(g["fp_class"].values())==g["pred"],"FP attribution")
        require(5*g["pred"]<=sum(g["samples"].values())<=y["observations"],"minimum run")
        require(g["samples"]["hit"]+g["false_forward"]+g["withheld"]+g["suppressed"]
                +g["missed_observations"]==y["rev"],"reference decomposition")
        require(g["withheld"]<=g["unknown"]<=y["observations"],"abstention")


def replay(stage,quick=False):
    data=get(stage+"-counts")
    seals=get(stage+"-seal")["scenes"]
    expect={"A"} if stage=="dev" else set("NBCX")
    require(set(data)==set(seals),"cases")
    total=dict(reference=0,streams=0,geometry=0,actions=0,points=0,windows=0)
    for i,views in data.items():
        require(set(views)==set(seals[i]["views"])==expect,"view set")
        baseline=views["A" if stage=="dev" else "N"]
        total["reference"]+=baseline["behavior"]["n"]
        for lens,q in views.items():
            pin=seals[i]["views"][lens]
            require(H.fullmatch(pin["input"]) and H.fullmatch(pin["output"]),"array hashes")
            require(all(q["scope"][k]==baseline["scope"][k]
                        for k in ("eligible","tracks","opportunities","static")),"observation scope")
            require(all(q["behavior"][k]==baseline["behavior"][k] for k in
                        ("n","observations","rev","covered")),"view comparability")
            geometry(q,pin)
            motion(q,pin)
            total["streams"]+=1
            total["geometry"]+=len(MAPS)
            total["actions"]+=len(SIGN)
            total["points"]+=pin["points"]
            total["windows"]+=q["scope"]["eligible"]
    require(total==get("audit")[stage],"audit count")
    if not quick:
        same(all_results(data,stage),get(stage+"-results"),"pooled "+stage)


def diagnostic():
    d=get("sensitivity")
    q=get("test-results")
    r=get("test-counts")
    geo=q["pooled"]["geometry"]
    require(d["supplement"] is True and set(d["scenes"])==set(r),"optional scope")
    require(set(d["counts"])==set(d["macro"])==set("PASGBHEL"),"controls")
    for k,scene in d["scenes"].items():
        s=scene["scope"]
        require(s["before"]>=s["tracks"] and all(s[x]==r[k]["N"]["scope"][x]
                for x in ("tracks","eligible","opportunities")),"novel cars")
        require(all(0<=v<=s["tracks"] for v in scene["macro_sum"].values()),"weights")
    for m,groups in d["counts"].items():
        same(sum(s["macro_sum"][m] for s in d["scenes"].values())/q["scope"]["tracks"],
             d["macro"][m],"vehicle mean")
        for key,row in groups.items():
            n=geo[m][key]
            require(row["n"]==n["n"] and row["hit"]==n["hit"] and row["unavailable"]==n["n"]-n["finite"],
                    "geometry recount")
            require(row["low"]+row["high"]+row["hit"]==n["finite"],"signed errors")
            require(0<=row["lost"]<=row["hit"] and 0<=row["recovered"]<=n["n"]-n["hit"]
                    and row["exact"]==row["hit"]+row["recovered"]-row["lost"],"endpoint control")
            if m=="G":
                require(row["exact"]==row["n"],"known camera")
        for k,v in groups["new"].items():
            require(v==sum(groups[t][k] for t in ("near","medium","far")),"range groups")
    both=d["joint"]
    require(sum(both.values())==geo["P"]["new"]["n"] and
            all(both[m]+both["both"]==geo[m]["new"]["hit"] for m in ("P","A")),"paired outcomes")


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
    sources_and_pins()
    audit=get("audit")
    require(audit["mismatches"]==0 and audit["ordered_draws"]==729 and audit["paired_intervals"]==3,
            "independent audit")
    for stage in ("dev","test"):
        replay(stage,quick)
    diagnostic()
    limits=get("limits")
    require(limits["exploratory"] is True and set(limits["conditions"])=={"P","C"},"bounds")
    for rows in limits["conditions"].values():
        require(set(rows)==set("NBCX"),"lenses")
        for v in rows.values():
            n=v["scenes"]
            require(n==len(TEST) and 0<=v["low"]<=v["high"] and v["median_error"]>=0,"scale")
            require((v["high"]>.55)==(v["outside"]>0) and (v["low"]>.55)==(v["outside"]==n),"range")
            yes,est,agree=v["outside"],v["bound"],v["matches"]
            common=agree+yes+est-n
            require(common%2==0 and max(0,yes+est-n)<=common//2<=min(yes,est)
                    and 0<=agree<=n,"coincidence")
    toy=get("demo")
    require(toy["mild"][1]["lengths"]==[8,8] and min(toy["strong"][1]["lengths"])<7.5,"toy scope")
    ui=get("screen")
    require(ui["states"]==len(SIZES)*len(STORY) and ui["errors"]==ui["network"]==0,"screens")
    require(ui["dimensions"]==[list(v) for v in SIZES] and ui["choices"]==len(STORY),"viewports")
    require(ui["slider"] and ui["keyboard"] and ui["play"],"interaction")
    require(ui["video"]==dict(width=1600,height=900,seconds=SEC,frames=SEC*30,fps=30,
                              codec="h264",audio=False,decoded=True),"movie")
    require((REPORT/"tables.md").read_text("utf-8")==text(),"generated tables")
    require((REPORT/"index.html").read_text("utf-8")==html(),"generated player")
    if create:
        MANIFEST.write_bytes(sums.encode("ascii"))
    verdict=get("test-results")["decision"]
    print("LM01 verified",len(files),"hashed files;",audit["test"]["streams"],"evaluation streams;",
          "geometry:",verdict["geometric"],"transfer:",verdict["transfer"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true",help="creator only, refresh checksums")
    parser.add_argument("--quick",action="store_true",help="skip repeated bootstrap calculations")
    a=parser.parse_args()
    verify(a.write,a.quick)
