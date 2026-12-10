"""Inventory the local field archives and register reviewable observations."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parent.parent
CAMS=("top_left","bottom_left","bottom_right")
MOVEMENT=("origin","observation","action","direction","facility")
TRACK=("tracking","detection","observation","direction")
FAMILIES={
 "ParkingVisualObservability":"cbebfa3","ParkingEventEvidence":"5bb5f3e","ParkingCountDelta":"cc356a6",
 "ParkingCountRelative":"1fa975f","ParkingHistoricalValidation":"0ae8004","ParkingPartialCount":"00926d6",
 "ParkingDirectObservation":"cd9144f","ParkingDirectCount":"9088b73","ParkingMovingCount":"6531a85"
}
MOVING_REFS={"simultaneous-review":"179ac90","aisle":"cc96d98","causal-provisional":"cbfb627",
 "causal-provisional-full":"ed8941f","presence-audit":"fc41cda","joint-episode-audit":"dd4d80e",
 "observation-gap":"ce98cc1","count-hypotheses":"6531a85","presence-memory":"0041eaf",
 "motion-release":"fd99085","first-180":"13da93b","unsigned-events":"e53eff3",
 "causal-link-stage2-package":"fbeb352","continuous-behavior":"a92e1ff","common-floor":"13d37d3",
 "pixel-recovery-final":"9e2317e","hybrid-recovery":"c35b32a","crossing-recovery":"7033e95",
 "anonymous-recovery":"1253c57","common-merge-audit":"cfaef44","temporal-field":"1c02a3e",
 "local-sequential":"c4c2ead","separate-decisions":"45454b0","causal-auto":"09498e2",
 "causal-link-audit-coordinates":"fbeb352","causal-link-audit":"5784873",
 "causal-link-audit-complete":"5784873","causal-link-audit-frozen":"5784873","circumstantial":"25f7ffd"}
STUDIES=dict(zip(range(77,87),("8b25b22","b2e13a9","b885879","f87bca2","d7e51a8",
    "bb30358","a8442ed","3385b7b","d65aee1","fade74d"),strict=True))
SKIP={"venv",".venv","__pycache__","node_modules","weights","browser-review","check-chromium",
      "chrome-local","chrome-public","chromium","cache","Extensions","GPUCache","prefetched"}
REVIEW=re.compile(r"review|blind|annotat|candidate|case|unresolved|ledger|hypoth|error|followup|regression|audit|interval|diagnostic|conflict|evidence|presence|stress|pairs|(?:^|/)graph\.json",re.I)
UNKNOWN=re.compile(r"unknown|unresolved|unlabel|conflict|ambig|unverified|pending|uncertain|occluded|fragment|unmatch|held|indeterminate|미검증|미확정|판단 불가",re.I)
TIME_TOKEN=re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)|(?<![\w.])(\d{1,4}(?:\.\d+)?)\s*(?:초|seconds|s\b)",re.I)
TEXT_TERMS=re.compile(r"미확정|미검증|판단 불가|검수|unknown|unresolved|human.review|manual.review",re.I)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=REPO).decode("utf-8","replace")


def refs():
    rows=git("for-each-ref","--format=%(refname)%09%(objectname)","refs/heads","refs/remotes/origin","refs/tags")
    return [line.split("\t",1) for line in rows.splitlines() if line and "parking-human-validation" not in line]


def camera(value):
    if isinstance(value,int) and 0<=value<3:
        return CAMS[value]
    if isinstance(value,str):
        s=value.lower()
        for c in CAMS:
            if c in s:
                return c
        return {"cctv1":CAMS[0],"cctv2":CAMS[1],"cctv3":CAMS[2],"tl":CAMS[0],"bl":CAMS[1],"br":CAMS[2],"좌상":CAMS[0],"좌하":CAMS[1],"우하":CAMS[2]}.get(s)
    return None


def seconds(value):
    try:
        if isinstance(value,str) and ":" in value:
            m,s=value.split(":",1)
            return 60*int(m)+float(s)
        if isinstance(value,bool):
            return None
        n=float(value)
        return round(n,3) if 0<=n<=1230.5 else None
    except (TypeError,ValueError):
        return None


def times_text(text):
    for m,s,n in TIME_TOKEN.findall(str(text)):
        t=seconds(f"{m}:{s}" if m else n)
        if t is not None:
            yield t


def coords(values,size):
    if not isinstance(values,list) or not all(isinstance(v,(int,float)) for v in values[:4]):
        return None
    w,h=size
    if len(values)==2:
        x,y=values
        values=[x-w*.018,y-h*.022,x+w*.018,y+h*.022]
    if len(values)<4:
        return None
    b=[max(0,min(1,v/d)) for v,d in zip(values[:4],[w,h,w,h],strict=True)]
    return [round(v,5) for v in b] if b[0]<b[2] and b[1]<b[3] else None


def regions(row,cam,at,size=(864,486)):
    if not cam:
        return []
    box=coords(row.get("box",row.get("first_box",row.get("mark"))),size)
    return [{"camera":cam,"at":at,"box":box}] if box else []


def source_family(path,root):
    if not path.is_relative_to(root):
        clan=next((x for x in path.parts if x=="occlusion_ownership_75_01" or x=="independent_generalization_76_01"),"legacy-review")
        return clan,None
    part=path.relative_to(root).parts
    family=part[0]
    commit=FAMILIES.get(family)
    if family.startswith("ParkingRealityView"):
        n=re.search(r"\d+$",family)
        commit=STUDIES.get(int(n[0])) if n else None
    if family=="ParkingMovingCount" and len(part)>1:
        commit=MOVING_REFS.get(part[1])
    return family,commit


class Catalog:
    def __init__(self,root):
        self.root=root
        self.cases={}
        self.keys_by_pair={}
        self.log=[]
        self.raw_count=0
        self.unplaced=[]
        self.source_counts=Counter()
        self.slot_marks={}
        evidence=root/"ParkingMovingCount"/"joint-episode-audit"/"replay"/"observations-local.json"
        self.paths={}
        if evidence.is_file():
            for snapshot in read(evidence)["snapshots"].values():
                self.paths.update({key:(e["camera"],e["path"]) for key,e in snapshot["events"].items()})
        evidence=root/"ParkingMovingCount"/"causal-link-stage2-package"/"features-local.json"
        if evidence.is_file():
            for key,points in read(evidence).get("paths",{}).items():
                view=camera(key)
                if view:
                    self.paths.setdefault(key,(view,points))

    def add(self,path,locator,at,questions,cameras=(),targets=(),window=None,labels=None,key=None,
            ref=None,priority=1,compare=None,segments=None):
        at=seconds(at)
        family,commit=source_family(path,self.root) if ref is None else ref
        self.source_counts[family]+=1
        self.raw_count+=1
        cams=tuple(sorted(set(c for c in cameras if c in CAMS)))
        marks=list(targets)
        link={"study":family,"commit":commit,"source":str(path.relative_to(self.root)) if ref is None and path.is_relative_to(self.root) else str(path),
              "row":str(locator),"exact_time":at,"prior":compare,"cohort":"reused_development_video",
              "index_basis_commit":"6531a85","source_commit_verified":commit is not None}
        if labels:
            link["target_refs"]=labels
        if at is None:
            self.unplaced.append({**link,"questions":list(questions),"reason":"source has no unambiguous video time"})
            return
        if key is None:
            # Exact anonymous frame/interval anchors can share one form. Spatially
            # distinct named objects or pairs must keep their own target identity.
            key=("visual",at,cams if marks or labels else (),str(labels) if labels else
                 tuple((m["camera"],tuple(m["box"])) for m in marks))
        ident="RV-"+hashlib.sha256(json.dumps(key,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:14]
        case=self.cases.setdefault(ident,{"id":ident,"time":at,"start":max(0,at-8),"end":min(1230,at+10),
                          "cameras":[],"questions":[],"targets":[],"links":[],"priority":priority,"segments":[]})
        if window and window[0] is not None and window[1] is not None:
            case["start"]=min(case["start"],max(0,window[0]))
            case["end"]=max(case["end"],min(1230,window[1]))
        case["cameras"]=sorted(set(case["cameras"])|set(cams))
        case["questions"]=sorted(set(case["questions"])|set(questions))
        for t in marks:
            if t not in case["targets"]:
                case["targets"].append(t)
        for segment in segments or ():
            if segment not in case["segments"]:
                case["segments"].append(segment)
        case["links"].append(link)
        case["priority"]=max(case["priority"],priority)

    def trajectory(self,key):
        record=self.paths.get(str(key))
        if not record:
            return []
        cam,points=record
        return [{**m,"track":str(key)} for t,box in points[::max(1,len(points)//90)]
                for m in regions({"box":box},cam,t)]

    def pair_key(self,labels,t):
        k=tuple(sorted(tuple(x) for x in labels))
        starts=self.keys_by_pair.setdefault(k,[])
        for bucket in starts:
            if bucket[0]-5<=t<=bucket[1]+5:
                bucket[1]=max(t,bucket[1])
                return ("pair",k,bucket[0])
        starts.append([t,t])
        return ("pair",k,t)


def special(cat,path,rel,data):
    c=cat
    if rel.endswith("ParkingVisualObservability/blind-review-key-local.json") or rel.endswith("ParkingEventEvidence/blind-key-local.json"):
        for i,r in enumerate(data):
            c.add(path,r.get("case",r.get("id",i)),r.get("time"),MOVEMENT,
                  [camera(q) for q in r.get("cameras",[])],window=(seconds(r.get("start")),seconds(r.get("time")+12)),
                  compare=r,priority=3)
        return True
    if path.name.lower() in ("ai_pseudo_init_local.csv","ai_pseudo_init_global.csv"):
        tracks=defaultdict(list)
        for i,r in enumerate(data):
            if not UNKNOWN.search(str(r.get("state",""))):
                continue
            t=seconds(r.get("time_sec"))
            name=r.get("local_id") or r.get("global_id")
            if t is not None and name:
                tracks[(name,camera(r.get("cctv")),r.get("evidence_mode"))].append((t,i,r))
        for (name,cam,mode),samples in tracks.items():
            blocks=[]
            for item in sorted(samples,key=lambda x:x[0]):
                if not blocks or item[0]-blocks[-1][-1][0]>5 or item[0]-blocks[-1][0][0]>45:
                    blocks.append([])
                blocks[-1].append(item)
            for block in blocks:
                start,i,r=block[0]
                end=block[-1][0]
                marks=[{**m,"at":start} for m in c.slot_marks.get(name,[])]
                c.add(path,f"{i}..{block[-1][1]}",start,("parking","occupancy"),[cam],marks,
                      window=(start,end),labels=str(name),compare={"mode":mode,"samples":len(block),
                      "first":r,"last":block[-1][2]})
                c.raw_count+=len(block)-1
                c.source_counts[source_family(path,c.root)[0]]+=len(block)-1
        return True
    if "lifecycle/" in rel and rel.endswith("stream.jsonl"):
        cam=camera(rel)
        live={}
        done=[]
        for sample in data:
            frame=sample.get("frame")
            if not isinstance(frame,int):
                continue
            for variant in ("F","F_RAW"):
                for label in ("estimated","unknown","exit_candidates"):
                    for j,x in enumerate(sample.get(variant,{}).get(label,[])):
                        if not isinstance(x,dict):
                            continue
                        target=x.get("id",x.get("source",j))
                        signature=(variant,label,str(target),x.get("reason"))
                        last=live.get(signature)
                        if last is not None and frame-last[1]<=2:
                            last[1]=frame
                            last[2]+=1
                        else:
                            last=[frame,frame,1,x]
                            live[signature]=last
                            done.append((signature,last))
        for (variant,label,target,why),(start,end,num,x) in done:
            mid=(start+end)/4
            marks=regions(x,cam,mid,(480,270))
            c.add(path,f"{variant}/{label}/{target}/{start}-{end}",mid,
                  ("tracking","observation","action"),[cam],marks,
                  labels=f"{cam}:{variant}:{target}",window=(start/2,end/2),
                  compare={"samples":num,"first_frame":start,"last_frame":end,"reason":why,"sample":x})
            c.raw_count+=num-1
            c.source_counts[source_family(path,c.root)[0]]+=num-1
        return True
    if rel.endswith("review-index.json") and ("ParkingCountDelta" in rel or "ParkingCountRelative" in rel):
        clips=read(c.root/"ParkingEventEvidence"/"replay"/"clips-local.json")
        indexed=[x["record"] for x in clips if x.get("record",{}).get("source")=="prior_edge"]
        for i,r in enumerate(data):
            anchor=indexed[i] if i<len(indexed) else {}
            c.add(path,r.get("id",i),anchor.get("anchor"),MOVEMENT,[camera(anchor.get("camera"))],
                  compare=r,priority=3)
        return True
    if rel.endswith("graph.json") and isinstance(data,dict) and isinstance(data.get("slots"),list):
        cam=camera(data.get("camera")) or camera(rel)
        for i,r in enumerate(data["slots"]):
            events=r.get("source_visits",[])
            start=next((z["start"]/2 for z in events if isinstance(z.get("start"),(int,float))),0)
            rect=r.get("vehicle_bbox_proxy",r.get("bbox"))
            if not rect and isinstance(r.get("center"),list):
                rect=r["center"]
            marks=regions({"box":rect},cam,start,(480,270))
            name=f"{cam}:automatic:{i}"
            c.add(path,i,start,("parking","occupancy"),[cam],marks,labels=name,compare=r,priority=2)
        return True
    if rel.endswith("clips-local.json") and "ParkingEventEvidence" in rel:
        for i,x in enumerate(data):
            r=x.get("record",{})
            if r.get("anchor") is not None:
                c.add(path,i,r["anchor"],MOVEMENT,[camera(r.get("camera"))],compare=r,priority=2)
        return True
    if path.suffix==".html":
        for i,r in enumerate(data):
            if not isinstance(r,dict):
                continue
            if "views" in r and "tick" in r:
                t=seconds(r["tick"]/2)
                views=r["views"]
                marks=[m for v in views for m in regions(v,camera(v.get("file")),t,(480,270))]
                c.add(path,r.get("case",i),t,("identity","action","observation") if r.get("type")=="pair" else MOVEMENT,
                      [camera(v.get("file")) for v in views],marks,compare=r,priority=3)
            elif "camera" in r and "time" in r:
                cam=camera(r["camera"])
                t=seconds(r["time"])
                c.add(path,r.get("key",i),t,("detection","parking","occupancy"),[cam],compare=r,priority=3)
        return True
    if rel.endswith("native/pairs-local.json") or rel.endswith("review-diagnostics.json") and "RealityView85" in rel:
        for i,r in enumerate(sorted(data,key=lambda x:x.get("tick",x.get("frame",0)))):
            labels=r.get("locals")
            if not labels:
                continue
            t=seconds(r.get("tick",r.get("frame",0))/2)
            if t is None:
                continue
            marks=[{**m,"track":f"pair:{v.get('camera')}:{v.get('id')}"} for v in r.get("observations",[])
                   for m in regions(v,camera(v.get("camera")),t,(480,270))]
            c.add(path,i,t,("identity","tracking"),[camera(x[0]) for x in labels],marks,
                  labels=labels,key=c.pair_key(labels,t),compare=r,priority=2)
        return True
    if rel.endswith("ParkingEventEvidence/replay/metrics.json"):
        clips=read(c.root/"ParkingEventEvidence"/"replay"/"clips-local.json")
        anchors=[x["record"] for x in clips if x.get("record",{}).get("source")=="prior_edge"]
        for i,r in enumerate(data.get("field_edge_case_audit",[])):
            record=anchors[i] if i<len(anchors) else {}
            c.add(path,f"field_edge_case_audit/{i}",record.get("anchor"),MOVEMENT,
                  [camera(r.get("camera"))],compare=r)
        return True
    if rel.endswith("evaluation-only-annotation-queue.json"):
        for i,r in enumerate(data.get("tasks",[])):
            c.add(path,i,r["frame"]/2,("detection",),[camera(r["camera"])],compare=r,priority=2)
        return True
    if rel.endswith("work-three-view-sealed.json"):
        for r in data["records"]:
            c.add(path,r["id"],r["first_s"],MOVEMENT,window=(r["first_s"],r["end_s"]),
                  segments=[{"start":max(0,r["first_s"]-5),"end":min(1230,r["first_s"]+8)},
                            {"start":max(0,r["end_s"]-8),"end":min(1230,r["end_s"]+5)}] if r["end_s"]-r["first_s"]>25 else [],
                  compare=r,priority=3)
        return True
    if rel.endswith("presence-audit/frozen/inference-local.json"):
        for pid,record in data["entire"]["D_presence_records"].items():
            ms=record["movements"]
            first,last=ms[0],ms[-1]
            marks=[m for q in ms for m in regions(q,camera(q["camera"]),q["first_pixel"])]
            marks.extend(m for q in ms for m in c.trajectory(q["move"]))
            segments=[{"start":max(0,q["first_pixel"]-5),"end":min(1230,q["last_observation"]+5)} for q in ms]
            c.add(path,pid,first["first_pixel"],MOVEMENT+("tracking",),[camera(x["camera"]) for x in ms],
                  marks,window=(first["first_pixel"],last["last_observation"]),labels=pid,
                  compare=record,segments=segments,priority=3)
        return True
    if rel.endswith("review/intervals/index.json"):
        for i,r in enumerate(data):
            s=r["start_seconds"]
            c.add(path,i,r["sample_tick"]/2,("tracking","action","observation"),[camera(r["camera"])],
                  window=(s,s+r["duration_seconds"]),compare=r,priority=2)
        return True
    if rel.endswith("journal-sealed.json") or rel.endswith("continuation-sealed.jsonl"):
        for t,note,decisions in data:
            if decisions or UNKNOWN.search(note):
                c.add(path,t,t,MOVEMENT,compare={"memo":note,"decisions":decisions},priority=2)
        return True
    return False


def generic(cat,path,data):
    """Handle explicitly unresolved or review-index records with known time units."""
    def visit(obj,branch=(),context=None,marked=False):
        if isinstance(obj,list):
            for i,v in enumerate(obj):
                visit(v,(*branch,i),context,marked)
            return
        if not isinstance(obj,dict):
            return
        ctx=dict(context or {})
        for k in ("camera","cam","view","tile","cameras","cctv"):
            if k in obj:
                ctx[k]=obj[k]
        low="/".join(str(x) for x in branch).lower()
        states=[str(v) for k,v in obj.items() if re.search("status|state|reason|label|result|decision|evidence",k,re.I)
                and isinstance(v,str)]
        explicit=marked or bool(re.search("review|blind|case|candidate|unresolved|conflict|annotat|handoff|followup",low,re.I))
        uncertain=any(UNKNOWN.search(s) for s in states)
        t=next((n for k in ("time","t","seconds","video_s","time_s","time_sec","timestamp","PTS","GT_PTS","first_s","visual_start_s","event_s","start_s","work_s",
                           "start_seconds","observed_s","first_pixel","decision_s","work_t","tick_s")
                if (n:=seconds(obj.get(k))) is not None),None)
        if t is None and "sample_tick" in obj and isinstance(obj["sample_tick"],(int,float)):
            t=seconds(obj["sample_tick"]/2)
        if t is None and explicit:
            for name in ("window_s","range_s","span","window","clip"):
                v=obj.get(name)
                if isinstance(v,list) and len(v)>=2 and all(isinstance(s,(int,float)) for s in v[:2]):
                    t=seconds(v[0]);break
        if t is None and explicit:
            t=next((second for k in ("case","description","note","memo","evidence") if isinstance(obj.get(k),str)
                    for second in times_text(obj[k])),None)
        if t is None and (explicit or uncertain):
            t=ctx.get("_anchored_time")
        if t is not None and not isinstance(branch[-1] if branch else "",str):
            ctx["_anchored_time"]=t
        if (explicit or uncertain) and t is not None:
            cams=[camera(ctx.get(k)) for k in ("camera","cam","view","tile","cctv")]
            cams += [camera(q) for q in (ctx["cameras"] if isinstance(ctx.get("cameras"),list) else [])]
            cam=next((x for x in cams if x),None)
            qs=("identity","tracking","observation") if re.search("pair|handoff|association|cross|reid",low+"/"+path.name,re.I) else MOVEMENT
            if re.search("parking_slot|stall|occup|space|slots",low+"/"+path.name,re.I):
                qs=("parking","occupancy","observation")
            if re.search("merge|switch|tracking|detec",low+"/"+path.name,re.I):
                qs=tuple(sorted(set(qs+TRACK)))
            direct_end=next((q for x in ("end_s","end_seconds","end","last_s","visual_end_s") if (q:=seconds(obj.get(x))) is not None),None)
            if direct_end is None:
                for field in ("window_s","range_s","span"):
                    endpoint=obj.get(field)
                    if isinstance(endpoint,list) and len(endpoint)>=2:
                        direct_end=seconds(endpoint[1]);break
            evidence_keys=("local_id","slot_id","vehicle","track_id","presence","global_id")
            label=next((obj[k] for k in evidence_keys if isinstance(obj.get(k),(str,int))),None)
            is_slot=bool("local_id" in obj and re.search(r"^C\d_S\d+$",str(obj["local_id"])))
            legacy_marks=[{**m,"at":t} for m in cat.slot_marks.get(str(label),[])] if is_slot else []
            if is_slot and ("epoch" not in obj):
                qs=tuple(sorted(set(qs+("parking","occupancy"))))
            cat.add(path,"/".join(map(str,branch)),t,qs,cams,regions(obj,cam,t) or legacy_marks,
                    window=(t,direct_end),labels=label,compare={k:v for k,v in obj.items()
                    if isinstance(v,(str,bool,int,float)) or v is None},priority=2 if uncertain else 1)
        elif (explicit or uncertain) and branch and isinstance(branch[-1],int):
            if any(isinstance(obj.get(k),(str,int)) for k in ("id","case","key","slot_id","track_id")) and (
                   uncertain or re.search("review|case|candidate|annotation|unresolved",low+"/"+path.name,re.I)):
                cat.add(path,"/".join(map(str,branch)),None,("observation",),compare={
                    k:v for k,v in obj.items() if isinstance(v,(str,bool,int,float))})
        for k,v in obj.items():
            if isinstance(v,(dict,list)):
                visit(v,(*branch,k),ctx,False)
    visit(data,marked=bool(re.search("review|blind|case|candidate|annotat|handoff|followup",path.stem,re.I)))


def streaming_validation(cat,path):
    """Keep unresolved runs from the human-review validation journal, not every preview row."""
    active={}
    runs=[]
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row=json.loads(line)
            sample=row["payload"]
            t=seconds(sample.get("time_sec"))
            name=sample.get("local_id")
            state=sample.get("state") or sample.get("visual_state")
            why=sample.get("unknown_reason")
            if not name or t is None or not sample.get("source_frame_verified") or not (
                UNKNOWN.search(str(state)) or UNKNOWN.search(str(sample.get("visual_state")))):
                continue
            key=(name,camera(sample.get("camera")),str(state),str(why))
            current=active.get(key)
            if current and 0<=t-current["end"]<=3 and t-current["start"]<=45:
                current.update(end=t,last=row["sequence"],count=current["count"]+1)
            else:
                current={"start":t,"end":t,"first":row["sequence"],"last":row["sequence"],
                         "count":1,"sample":{k:sample.get(k) for k in
                             ("state","visual_state","unknown_reason","owner_level","evidence_source","slot","local_id")}}
                active[key]=current
                runs.append((key,current))
    for (name,cam,state,why),run in runs:
        t=run["start"]
        marks=[{**m,"at":t} for m in cat.slot_marks.get(name,[])]
        cat.add(path,f'{run["first"]}..{run["last"]}',t,("parking","occupancy","observation"),[cam],marks,
                labels=name,key=("slot-journal",cam,name,t,state,why),window=(t,run["end"]),compare=run,priority=2)
        cat.raw_count+=run["count"]-1
        cat.source_counts[source_family(path,cat.root)[0]]+=run["count"]-1


def media_for_early(cat,root):
    # Original location data here only supplies review marks. It never enters inference.
    for ref in ("origin/research/human-slot-review","origin/research/manual-init-experiments","main"):
        try:
            data=json.loads(git("show",f"{ref}:slots.json"))
            commit=git("rev-parse",ref).strip()
        except (subprocess.CalledProcessError,ValueError):
            continue
        try:
            import cv2 as cv
            import numpy as np
            from sys import path as import_paths
            native_path=str(REPO/"parking_reality_view"/"study-partial-count")
            if native_path not in import_paths:
                import_paths.insert(0,native_path)
            from native import projection
            raw=read(root/"ParkingRealityView77"/"study77-original"/"metrics.json")
            matrices=projection(raw["monitor_grid"]["grid_xy"],1920,1080)
            rois=json.loads(git("show",f"{ref}:rois.json"))
        except (ImportError,ValueError,KeyError,OSError,subprocess.CalledProcessError):
            matrices=rois=None
        nodes=data.get("slots",data) if isinstance(data,dict) else data
        if isinstance(nodes,dict):
            nodes=list(nodes.values())
        if not isinstance(nodes,list):
            continue
        for i,r in enumerate(nodes):
            if not isinstance(r,dict):
                continue
            name=r.get("local_id",r.get("key",r.get("id",r.get("slot_id",r.get("name",i)))))
            target=r.get("polygon",r.get("points",r.get("region",r.get("point"))))
            cam=camera(r.get("cctv"))
            marks=[]
            if matrices is not None and cam and isinstance(target,list):
                model=rois.get(r.get("cctv"),{})
                if model.get("mode")=="perspective" and len(model.get("points",[]))==4:
                    w,h=model["output_size"]
                    mat=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),
                                                   np.float32(model["points"]))
                    if len(target)==4 and all(isinstance(x,(float,int)) for x in target):
                        x,y,b,d=target
                        points=[[x,y],[b,y],[b,d],[x,d]]
                    elif len(target)==2 and all(isinstance(x,(float,int)) for x in target):
                        x,y=target
                        points=[[x-8,y-8],[x+8,y+8]]
                    elif all(isinstance(x,list) and len(x)==2 for x in target):
                        points=target
                    else:
                        points=[]
                    if points:
                        mapped=cv.perspectiveTransform(np.float32([points]),matrices[CAMS.index(cam)]@mat)[0]
                        marks=regions({"box":[*mapped.min(axis=0).tolist(),*mapped.max(axis=0).tolist()]},cam,0)
            # Legacy operator coordinates without their source coordinate-space
            # transform stay in the comparison record, never overlaid as panel pixels.
            if marks:
                cat.slot_marks.setdefault(str(name),marks)
            cat.add("slots.json",i,0,("parking","occupancy"),[cam],marks,labels=str(name),
                    ref=(ref,commit),key=("legacy_slot",str(name),str(target),0),compare=r,priority=2)
            if ref=="origin/research/human-slot-review":
                late=[{**m,"at":900} for m in marks]
                cat.add("slots.json",i,900,("parking","occupancy"),[cam],late,labels=str(name),
                        ref=(ref,commit),key=("legacy_slot",str(name),str(target),900),compare={"slot":name},priority=2)


def scan(root,out):
    cat=Catalog(root)
    media_for_early(cat,root)
    legacy=Path(os.environ.get("USERPROFILE",Path.home()))/"OneDrive"/"Desktop"/"parking_slot_engine"/"user_data"/"autonomous_research"
    old_places=[legacy/name for name in ("occlusion_ownership_75_01","independent_generalization_76_01",
                "human_review","human_compare_0_01","human_compare_900_01","new_slot_human_gt_01",
                "physical_slot_region_review_01","ownership_review_01","unified_review_01","unified_review_02",
                "unified_review_03","independent_field_validation_01") if (legacy/name).is_dir()]
    for directory in sorted(root.iterdir())+old_places:
        if not directory.is_dir() or not (directory.name.startswith("Parking") or directory.name=="ConnectHyundaiParking" or directory in old_places):
            continue
        if directory.name=="ParkingHumanValidation":
            continue
        for here,dirs,files in os.walk(directory):
            dirs[:]=sorted(d for d in dirs if d not in SKIP and "chrome" not in d.lower())
            for filename in sorted(files):
                p=Path(here)/filename
                extension=p.suffix.lower()
                if extension not in (".json",".jsonl",".csv",".html",".md",".txt"):
                    continue
                rel=p.relative_to(root).as_posix() if p.is_relative_to(root) else "legacy/"+p.relative_to(legacy).as_posix()
                before=cat.raw_count
                state="inventoried"
                if re.search(r"(?:^|[/_-])(?:synthetic|kitti|kitti-new|public-dataset)(?:[/_.-]|$)",rel,re.I) or ("/common-merge-audit/regression/" in rel):
                    state="non-field"
                elif rel.startswith("legacy/independent_generalization_76_01/") and not re.search("HISTORICAL_REVIEW_SCOPE|RESEARCH_76",rel,re.I):
                    state="separate dataset or provenance; no join to historical video"
                elif REVIEW.search(rel) or rel.startswith("legacy/"):
                    try:
                        data=None
                        if extension==".html" and re.search(r"review|blind",rel,re.I) and p.stat().st_size<10_000_000:
                            text=p.read_text(encoding="utf-8-sig")
                            obj=re.search(r'<script[^>]+type="application/json"[^>]*>\s*(.*?)</script>',text,re.S)
                            if obj:
                                data=json.loads(obj[1])
                        elif extension in (".json",".jsonl",".csv"):
                            if filename=="VALIDATION_JOURNAL.jsonl" and rel.startswith("legacy/new_slot_human_gt_01/"):
                                streaming_validation(cat,p)
                            elif p.stat().st_size>24_000_000:
                                state="large derived stream; inventoried"
                            elif extension==".json":
                                data=read(p)
                            elif extension==".jsonl":
                                data=[json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                            else:
                                with p.open(encoding="utf-8-sig",newline="") as f:
                                    data=list(csv.DictReader(f))
                        elif extension in (".md",".txt") and p.stat().st_size<1_000_000:
                            for i,line in enumerate(p.read_text(encoding="utf-8-sig",errors="replace").splitlines(),1):
                                if TEXT_TERMS.search(line):
                                    for t in times_text(line):
                                        cat.add(p,i,t,MOVEMENT,compare={"source_note":line[:800]})
                        if data is not None and not special(cat,p,rel,data):
                            generic(cat,p,data)
                        if state=="inventoried":
                            state="scanned; no addressable rows" if cat.raw_count==before else "registered"
                    except (ValueError,TypeError,OSError,KeyError,IndexError,OverflowError) as exc:
                        state="adapter error: "+type(exc).__name__
                cat.log.append({"path":rel,"status":state,"registered":cat.raw_count-before})
    branches=refs()
    # Inspect each unique version of each research report on all available refs.
    unique={}
    for ref,commit in branches:
        listing=git("ls-tree","-r",commit)
        for line in listing.splitlines():
            header,_,path=line.partition("\t")
            if not re.search(r"(?:reports/|research-reports/).+\.(?:md|txt)$",path,re.I):
                continue
            oid=header.split()[-1]
            unique.setdefault((oid,path),[]).append((ref,commit))
    report_meta=[]
    for (oid,path),versions in sorted(unique.items(),key=lambda x:x[0][1]):
        body=git("cat-file","-p",oid)
        terms=0
        for i,line in enumerate(body.splitlines(),1):
            if not TEXT_TERMS.search(line):
                continue
            terms+=1
            if len(line)>1500 or re.search(r"synthetic|합성|Kitti",line,re.I):
                continue
            for t in times_text(line):
                ref,commit=versions[0]
                cat.add(path,i,t,MOVEMENT,ref=(ref,commit),compare={"source_note":line[:800],
                        "additional_refs":versions[1:]},priority=1)
        report_meta.append({"path":path,"blob":oid,"refs":versions,"review_mentions":terms})
    out.mkdir(parents=True,exist_ok=True)
    payload={"cases":sorted(cat.cases.values(),key=lambda q:(-q["priority"],q["time"],q["id"])),
             "unplaced":cat.unplaced,"raw_count":cat.raw_count,"source_counts":dict(cat.source_counts),
             "report_inventory":report_meta,"file_inventory":cat.log,"ref_inventory":branches}
    (out/"catalog.json").write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    print(json.dumps({"raw":cat.raw_count,"registered":len(cat.cases),"unplaced":len(cat.unplaced),
                      "deduplicated":cat.raw_count-len(cat.cases)-len(cat.unplaced),"refs":len(branches),
                      "reports":len(report_meta),"files":len(cat.log),
                      "errors":sum(x["status"].startswith("adapter error") for x in cat.log)},ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    scan(**vars(p.parse_args()))
