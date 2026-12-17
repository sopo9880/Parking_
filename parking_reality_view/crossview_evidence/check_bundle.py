"""Standard-library checks for the CE01 public evidence package; no local CCTV required."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

CODE = Path(__file__).resolve().parent
BASE = CODE.parent
REPORT = BASE / "reports/crossview-evidence"
MANIFEST = REPORT / "sha256sums.txt"
SCRIPTS = set(""".gitattributes PROTOCOL_ko.md DIAGNOSTIC_ko.md README.md ce_io.py ce_field.py
                  change.py ce_public.py ce_score.py ce_diag.py ce_audit.py ce_publish.py
                  check_bundle.py test_ce.py render.py""".split())
PUBLISHED = set(""".gitattributes README.md validation.md journal.md index.html metrics.json
                    CE01.png CE01.mp4 sha256sums.txt""".split())


def check(x, reason):
    if not x:
        raise ValueError(reason)


def numeric(v):
    """No arbitrary strings, IDs, opaque encodings or per-frame matrices in the data section."""
    if isinstance(v,dict):
        for k,x in v.items():
            check(re.fullmatch(r"[a-zA-Z0-9_-]{1,40}",k), "Invalid aggregate key")
            check(k not in {"tick","path","timestamps","anchors","image","coordinates","key","centroids",
                            "active","grid","samples","centers_xy","filename","location","labels","filename_id",
                            "xyxy","weights","source","plate","local","file","camera","frames"}, "Private key")
            numeric(x)
    elif isinstance(v,list):
        check(len(v)<=6, "Only short summaries are published")
        for x in v:
            numeric(x)
    else:
        check(v is None or isinstance(v,(int,float)) and math.isfinite(v) and abs(v)<10**8,"Not an aggregate")


def arithmetic(data):
    check(data["study"]=="CE01" and data["base"]=="d07a895","Research version")
    check(set(data)=={"study","base","seals","data","versions"},"Unexpected metadata")
    check(all(re.fullmatch("[a-f0-9]{64}",s) for s in data["seals"].values()),"Bad digest")
    check(all(re.fullmatch(r"[0-9.]+",v) for v in data["versions"].values()),"Unexpected version")
    numeric(data["data"])
    site, pub, audit, diag = [data["data"][k] for k in ("site","public","audit","diagnostic")]
    check(site["abs_error"] == sum(c["abs_error"] for c in site["panels"]) == 172,"Local AE")
    check(site["exact"]==6 and site["n"]==94 and site["deductions"]==0,"Site decision")
    check(site["points"]=={"n":45,"12":15,"20":39,"30":44},"Local positive checks")
    for c in site["panels"]:
        check(c["n"]==c["low"]+c["equal"]+c["high"]==94,"Panel support")
    for name, trial in site["field"].items():
        check(not trial["decision"]["candidate"] and not diag[name]["decision"]["candidate"],"Local gate")
        for key,s in trial["rates"].items():
            check(s["n"]==(4*int(key)+1)*48**2,"Lag family size")
            check(s["locked"]==s["held"]==0 and s["best_lag_s"] is None,"Abstention")
            check(math.isclose(s["peak"],diag[name]["rates"][key]["raw"]),"Fixed peak")
    for control in site["controls"].values():
        check(control["None"]["passed"]==0 and control["None"]["selected"] is None,"Null control")
        for d in ("1","-1"):
            check(control[d]["recovery"]==6 and control[d]["selected"]==int(d),"Delay control")
    methods = pub["methods"]
    t,x = methods["T"]["all"],methods["X"]["all"]
    check(pub["all_bundles"]==4572 and pub["eligible"]+pub["skipped"]==36,"Public setup")
    check(set(methods)==set("TXNOLG"),"Arms")
    for name,m in methods.items():
        a = m["all"]
        check(a["n"]==4571 and a["truth"]==249924,"Evaluation denominator")
        for section in ("links","additional","strict_new","active_new"):
            q=m[section]
            check(q["n"]==q["same"]+q["different"]+q["unknown"],"Link accounting")
        for r in [a,*m["strata"].values()]:
            check(r["total"]-r["truth"]==r["unknown_only"]+r["remaining_duplicates"]+r["seen_on_free"]
                  -r["missed_occupied"]-r["collapsed_different"],"Count decomposition")
            check(r["total"]==r["unknown_only"]+r["known_count"],"Unknown groups")
            check(r["exact"]+r["over"]+r["under"]==r["n"],"Error classes")
            check(r["exact"]==r["joint"]+r["wrong_at_exact"] and r["joint"]<=r["exact_locations"],"Joint")
            for k,numerator in (("mae","abs_error"),("mapped_mae","mapped_error")):
                check(math.isclose(r[k],r[numerator]/r["n"],abs_tol=1.e-12),"Mean error")
        for keys in (["day"+str(i) for i in range(1,9)],["conflict","agree"],["lagged","same_minute"]):
            for col,val in a.items():
                if col not in ("mae","mapped_mae"):
                    check(sum(m["strata"][k][col] for k in keys)==val,name+":"+col)
        check(t["total"]-a["total"]==sum(a[c]-t[c] for c in
              ("correct_collapse","collapsed_different","unverified_collapse")),"Debit reconciliation")
        check(m["macro"]["n"]==81,"Camera subsets")
    p = pub["patterns"]
    check(x["joint"]-t["joint"]==p["gain_joint"]-p["lose_joint"]==46,"Joint change")
    check(pub["gates"]["passed"]==all(pub["gates"]["checks"].values())==False,"Decision")
    check(sum(pub["gates"]["checks"].values())==5,"Five of eight gates")
    e=pub["events"]
    for item in e.values():
        check(item["n"]==sum(item[k] for k in ("missing","both","one","neither")),"Vehicle boxes")
    for k,v in e["all"].items():
        check(v==e["same_minute"][k]+e["lagged"][k]==sum(e[g][k] for g in ("same","different","unknown")),
              "Pair-event partition")
    cf=audit["counterfactual"]
    check(cf["removed"]==cf["known"]+cf["wrong"]+cf["unknown"]==t["total"]-x["total"],"Debit total")
    check(audit["new_joint"]["only_unknown"]==p["gain_joint"]==46,"Gain origin")
    check(audit["counts_checked"]==6*4572 and audit["scored"]==6*4571,"Second path")
    for name,r in audit["strict_joint"].items():
        check(r["strict_joint"]==11 and sum(r.values())==methods[name]["all"]["joint"],"Strict joint")
    return True


def report_tables(data):
    """Compare the published Korean tables to values recomputed from the numeric ledger."""
    lines=(REPORT/"validation.md").read_text(encoding="utf8").splitlines()
    rows=[[v.strip() for v in r.strip("|").split("|")] for r in lines if r.startswith("|")]

    def anchor(name):
        matches=[i for i,r in enumerate(rows) if r[0]==name]
        check(len(matches)==1, "Header mismatch: "+name)
        return matches[0]+2

    d=data["data"]
    metrics=d["public"]["methods"]
    i=anchor("기호 및 차이")
    amounts=anchor("방법")
    for j,k in enumerate("TXNOLG"):
        m=metrics[k]
        r=m["all"]
        check(rows[i+j][0].startswith(k+" ·"),"Study arm")
        link=m["links" if k=="T" else "additional"]
        text=" / ".join(str(link[key]) for key in ("same","different","unknown"))
        check(rows[i+j][1]==("기준 " if k=="T" else "")+text,"Connection table")
        numbers=[f'{r["mae"]:.3f}',f'{r["mapped_mae"]:.3f}',str(r["exact"]),str(r["exact_locations"]),
                 str(r["joint"])]
        check(rows[i+j][2:]==numbers,"Accuracy table")
        debit=[format(r[a],",") for a in ("correct_collapse","collapsed_different","unverified_collapse",
                                           "remaining_duplicates")]
        check(rows[amounts+j][:5]==[k,*debit],"Debit table")
    i=anchor("평가일")
    for n in range(1,9):
        a,b=[metrics[k]["strata"][f"day{n}"] for k in ("T","X")]
        cells=[str(n),format(a["n"],",")]
        cells += [f"{a[z]:,} → {b[z]:,}" for z in ("abs_error","mapped_error","joint")]
        check(rows[i+n-1]==cells,"Daily results")
    i=anchor("공식 위치")
    for n,k in enumerate(("same","different","unknown","all")):
        r=d["public"]["events"][k]
        check(rows[i+n][1:]==[format(r[z],",") for z in ("n","both","one","neither","missing")],
              "Event references")
    i=anchor("화면")
    for n,r in enumerate(d["site"]["panels"]):
        expected=[str(r["range"][0])+"~"+str(r["range"][1]),format(r["avg"],".3f"),
                  " / ".join(str(r[z]) for z in ("low","equal","high")),str(r["abs_error"])]
        check(rows[i+n][1:]==expected,"Site observations")


def release_files():
    for folder,names in ((CODE,SCRIPTS),(REPORT,PUBLISHED)):
        actual = {f.name for f in folder.iterdir() if f!=MANIFEST and f.name!="__pycache__"}
        check(actual==names-{"sha256sums.txt"},"Unexpected publication set: "+str(actual^names))
        for name in sorted(names-{"sha256sums.txt"}):
            f = folder/name
            check(not f.is_symlink() and f.is_file(),"File expected")
            if f.suffix not in (".mp4",".png"):
                raw=f.read_bytes()
                check(b"\r" not in raw and b"\0" not in raw,"LF-only UTF-8")
                txt=raw.decode("utf8")
                if name.endswith(".md"):
                    for target in re.findall(r"\]\(([^)\s]+)\)",txt):
                        if target.startswith(("https://","#")):
                            continue
                        dest = folder/target.split("#")[0]
                        check(dest==MANIFEST or dest.exists(),"Missing link: "+target)
            yield f


def manifest():
    return "".join(sha256(f.read_bytes()).hexdigest()+"  "+f.relative_to(BASE).as_posix()+"\n"
                   for f in sorted(release_files()))


def run(create=False):
    data=json.loads((REPORT/"metrics.json").read_bytes())
    arithmetic(data)
    report_tables(data)
    content = manifest()
    if create:
        MANIFEST.write_text(content,encoding="utf8",newline="\n")
    check(content.encode()==MANIFEST.read_bytes(),"File digest mismatch")
    print(f"CE01: {len(content.splitlines())} payload files; aggregate arithmetic, links and hashes OK")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--create",action="store_true")
    run(cli.parse_args().create)
