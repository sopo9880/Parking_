"""Build a private blind-review queue and footage-free public results from the actual replay."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np

from deliver83 import draw_model, heading, mark_camera, project
from deliver85 import markup
from frames82 import VIEWS, save
from observe83 import load, stream
from playback import encode


def outcome_rows(path):
    times=defaultdict(Counter)
    for row in stream(path/"inference"/"predictions.jsonl"):
        if row["supported"]:
            times[round(row["pts"]*2)][row["state"]]+=1
    return times


def blind(root,r85,logs,private,videos):
    raw=load(r85/"association-audited"/"review-diagnostics.json")
    native=load(root/"native"/"pairs-local.json") if (root/"native"/"pairs-local.json").exists() else []
    f=load(r85/"appearance"/"appearance-index.json")
    frames={(v["camera"],v["frame"],v["id"]):v for v in f}
    groups={}
    for r in native:
        key=tuple(map(tuple,r["locals"]))
        if key not in groups or max(r["baseline"],r["native"])>max(groups[key]["baseline"],groups[key]["native"]):
            groups[key]=r
    if not groups:
        for r in sorted(raw,key=lambda d:-d["scores"]["appearance"]):
            pair=tuple(map(tuple,r["locals"]))
            if pair in groups:
                continue
            ready=[]
            for cam,k in pair:
                for prior in range(r["frame"],r["frame"]-8,-1):
                    rec=frames.get((cam,prior,k))
                    if rec:
                        ready.append(rec)
                        break
            if len(ready)==2:
                groups[pair]={"locals":pair,"tick":r["frame"],"baseline":r["scores"]["appearance"],
                    "native":r["scores"]["appearance"],"observations":ready}
    seen=set()
    chosen=[]
    for ca,cb in ((0,1),(0,2),(1,2)):
        options=[r for r in groups.values() if tuple(x[0] for x in r["locals"])==(ca,cb)]
        strata=[sorted(options,key=lambda r:-max(r["baseline"],r["native"])),
                sorted(options,key=lambda r:-abs(r["native"]-r["baseline"])),
                sorted([r for r in options if all(v["motion"]=="PARKED" for v in r["observations"])],
                       key=lambda r:-r["baseline"])]
        for order,quota in zip(strata,(4,2,2),strict=True):
            picks=0
            used_t=[]
            for q in order:
                key=tuple(map(tuple,q["locals"]))
                if key in seen or any(abs(q["tick"]-t)<36 for t in used_t):
                    continue
                seen.add(key)
                used_t.append(q["tick"])
                slots=[]
                for item in q["observations"]:
                    a,b,c,d=item["box"]
                    slots.append({"file":videos[item["camera"]],"mark":[(a+c)/2,(b+d)/2]})
                chosen.append({"type":"pair","tick":q["tick"],"views":slots})
                picks+=1
                if picks==quota:
                    break
    tracked=set()
    for cam,deck in enumerate(logs):
        local=load(root/"event-replay"/f"{VIEWS[cam]}-journal.json")["events"]
        for q in (x for x in local if x["event"] in ("VISIBLE_VACANCY","FOV_EXIT_CANDIDATE","OCCLUSION_CANDIDATE") and x["tick"]>1200):
            t=q["tick"]
            if (cam,q["id"]) in tracked or any(abs(v["tick"]-t)<14 for v in chosen if v["type"]=="event"):
                continue
            objects=[v for bunch in deck[t]["events"].values() for v in bunch]
            vehicle=next((v for v in objects if v["id"]==q["id"]),None)
            if vehicle is None:
                continue
            tracked.add((cam,q["id"]))
            chosen.append({"type":"event","tick":t,"views":[{"file":videos[cam],"mark":vehicle["contact"]}]})
            if sum(x["type"]=="event" for x in chosen)>=9:
                break
        if sum(x["type"]=="event" for x in chosen)>=9:
            break
    # No model score, evidence, prediction, raw identity or ranking category enters the exported queue.
    cases=sorted(chosen,key=lambda r:(r["tick"],r["type"]))
    for index,q in enumerate(cases,1):
        q["case"]=f"R86-{index:02}"
    markup(private/"blind-review.html",Path(__file__).with_name("review86.html").read_text(encoding="utf-8"),cases)
    return Counter(q["type"] for q in cases)


def run(a):
    private=a.root/"viewer"
    private.mkdir(parents=True,exist_ok=True)
    a.public.mkdir(parents=True,exist_ok=True)
    videos=[]
    models=[]
    for cam in VIEWS:
        filename=f"{cam}-cctv.mp4"
        videos.append(filename)
        dest=private/filename
        if not dest.exists():
            shutil.copyfile(a.r83/"reality-view"/cam/"cctv.mp4",dest)
        models.append(load(a.r84/"viewer"/cam/"progressive-final.json"))
        old=a.prior/f"{cam}-functional.obj"
        lines=old.read_text(encoding="utf-8").splitlines()
        lines[0]="# Parking Reality View study 86"
        lines.insert(1,"# Independent panel coordinates; generated map source study 84 and rendered in study 86")
        (a.public/old.name).write_text("\n".join(lines)+"\n",encoding="utf-8")
    shutil.copytree(a.r84/"viewer"/"review",private/"review",dirs_exist_ok=True)
    logs=[list(stream(a.root/"event-replay"/f"{cam}.jsonl")) for cam in VIEWS]
    occupancy=outcome_rows(a.legacy)
    cases=blind(a.root,a.r85,logs,private,videos)
    candidates=range(1320,2410)
    focus=max(candidates,key=lambda t:(bool(logs[1][t]["occupancy"]) and len(logs[1][t]["events"]["estimated"])>0,
               sum(len(deck[t]["events"]["estimated"]) for deck in logs),-abs(t-1940)))
    lo,hi=focus-16,focus+24
    alias={}
    def key(cam,k,public):
        if not public:
            return k
        if (cam,k) not in alias:
            alias[cam,k]=len(alias)+1
        return alias[cam,k]
    def payload(start,end,share):
        frames=[]
        for t in range(start,end):
            src=[deck[t] for deck in logs]
            counts=list(list(r["counts"].values()) for r in src)
            names=list(src[0]["counts"])
            stats={"methods":dict(zip(names,np.sum(counts,axis=0).tolist(),strict=True)),
                   "local_direct":[c[0] for c in counts],"local_estimated":[len(r["events"]["estimated"]) for r in src],
                   "local_confirmed":[len(r["events"]["observed"]) for r in src],
                   "unknown":sum(len(r["events"]["unknown"]) for r in src),
                   "candidate_links":0,"legacy":occupancy.get(t,{}),
                   "hybrid":sum(x["state"]=="OCCUPIED_CANDIDATE" for r in src for x in r["occupancy"].values())}
            cars=[]
            for c,r in enumerate(src):
                objs=[]
                for state in ("observed","estimated","unknown"):
                    for v in r["events"][state]:
                        if v["seconds_unseen"]>4 and state=="unknown":
                            continue
                        x,y=v["contact"]
                        box=v["box"]
                        obs=[key(c,v["id"],share),x,y,box[2]-box[0],box[3]-box[1],*v["velocity_px_s"],
                             state,"",v["class"],v["confidence"],None,None if share else box,
                             v["presence"],v["presence_basis"],v["event"],v["confirmed_tick"]]
                        objs.append(obs)
                cars.append(objs)
            frames.append([t,stats,cars])
        primary=next((v for c,r in enumerate(logs) for v in r[focus]["events"]["estimated"]),None)
        pair=[] if primary is None else [[next(c for c,r in enumerate(logs) if primary in r[focus]["events"]["estimated"]),primary["id"]]]
        marked=[[c,key(c,v,share)] for c,v in pair]
        return {"frames":frames,"private":not share,"videos":[] if share else videos,
                "maps":[{k:r[k] for k in ("unknown","floor","road","parking","lines")} for r in models],
                "candidates":[{"frame":focus,"locals":marked or [[0,0]],"scores":{"appearance":0,"generic":0,"handmade":0}}]}
    template=(Path(__file__).resolve().parents[1]/"study85"/"view85.html").read_text(encoding="utf-8")
    template=template.replace("연구 85","연구 86").replace("· 85","· 86").replace("다중 CCTV 차량 연결 검증","CCTV와 차량 존재 상태")
    template=template.replace("카메라 간 대응 근거","선택 차량의 관측 근거").replace("주황색은 검수 중인 후보입니다. 사람 검수 전에는 동일 차량 여부가 UNKNOWN입니다.","불투명 차량은 현재 확인, 반투명 차량은 추정, 윤곽 표시는 판단 불가입니다. 연구 76 설정 기반 점유와 차량 수를 별도로 표시합니다.")
    template=template.replace("['단순 합계','외형','외형·시간','추적 이력','이동 관계','보수적 운영']","['직접 검출','연구 84 E','무기한 기억 · 대조','8초 유지','이벤트 근거','지도 보조']")
    template=template.replace("$('method').value=keys[5]","$('method').value=keys[4]").replace("방식별 고유 관측 추정","선택 방식 패널 합")
    template=template.replace("후보 연결 <b>'+counts.candidate_links","자동 후보 점유 <b>'+counts.hybrid").replace("연결 메타데이터 UNKNOWN","존재 UNKNOWN·가림")
    template=template.replace("const view=overlay","const scored=[]; const view=overlay")
    template=template.replace("shape(corners,body,state==='observed',4);","ctx.globalAlpha=state==='estimated'?.46:1;shape(corners,body,state!=='unknown',4);")
    template=template.replace("if(view&&D.private","scored.push([ground(x,y,12),v]);ctx.globalAlpha=1; if(view&&D.private")
    template=template.replace(" info.textContent=",""" space.onclick=e=>{const bounds=space.getBoundingClientRect(),x=(e.clientX-bounds.left)*480/bounds.width,y=(e.clientY-bounds.top)*270/bounds.height;
  const first=scored.map(([p,v])=>[Math.hypot(p[0]-x,p[1]-y),v]).sort((a,b)=>a[0]-b[0])[0];
  if(first&&first[0]<25){const v=first[1];$('evidence').textContent='#'+v[0]+' · '+v[13]+' · 마지막 직접 관측 '+(v[16]/2).toFixed(1)+' s · '+v[15]+' · '+v[14];}};
  info.textContent=""")
    template=template.replace("+' · 추정 '+counts.local_estimated[cam];","+' · 추정 '+counts.local_estimated[cam]+(cam===0?' · R76 지원 Local 합 OCC '+(counts.legacy.OCCUPIED||0)+' / UNKNOWN '+(counts.legacy.UNKNOWN||0):'');")
    template=template.replace("+' / '+['좌상','좌하','우하'][r.locals[1][0]]","+' · 사건 구간'").replace("'UNKNOWN · OSNet '+r.scores.appearance.toFixed(3)+' · ResNet '+r.scores.generic.toFixed(3)+' · 색상·윤곽 '+r.scores.handmade.toFixed(3)+' · 검수 '+(review[selection]||'대기')","'차량을 선택하면 마지막 관측과 상태 근거를 확인할 수 있습니다.'")
    template=template.replace('<div id="review" class="review controls"><button data-verdict="same">같은 차량</button><button data-verdict="different">다른 차량</button><button data-verdict="uncertain">판단 불가</button><button id="export">평가 기록 저장</button><a href="./review/index.html">기존 차량 검수</a></div>','<div id="review" class="review controls"><a href="./blind-review.html">블라인드 사건 검수</a><button id="export" hidden></button></div>')
    markup(private/"index.html",template,payload(0,len(logs[0]),False))
    markup(a.public/"reality-view.html",template,payload(lo,hi,True))
    scenes=[cv.VideoCapture(str(private/name)) for name in videos]
    sources=[a.root/f"tmp-{name}.mp4" for name in ("public","local")]
    writers=[cv.VideoWriter(str(f),cv.VideoWriter_fourcc(*"mp4v"),8,(1440,h)) for f,h in zip(sources,(300,600),strict=True)]
    if not all(x.isOpened() for x in writers):
        raise OSError("Could not open demo writer")
    for cap in scenes:
        cap.set(cv.CAP_PROP_POS_FRAMES,lo)
    try:
        for t in range(lo,hi):
            maps=[]
            camera_cut=[]
            for c,cap in enumerate(scenes):
                got,image=cap.read()
                if not got:
                    raise OSError("Missing local evidence frame")
                state={s:[d|{"id":key(c,d["id"],True),"rgb":None} for d in values if d["seconds_unseen"]<=4]
                       for s,values in logs[c][t]["events"].items()}
                angle=.12+.006*(t-lo)
                space=draw_model(models[c],state,angle,{})
                maps.append(heading(space,f"Panel {c+1} | observed {len(state['observed'])}, estimated {len(state['estimated'])}"))
                camera_cut.append(heading(mark_camera(image,logs[c][t]["events"]),f"Monitor clock {t/2:.1f}s"))
            for _ in range(4):
                public_cut=np.hstack(maps)
                writers[0].write(public_cut)
                writers[1].write(np.vstack([np.hstack(camera_cut),public_cut]))
    finally:
        for obj in [*writers,*scenes]:
            obj.release()
    encode(sources[0],a.public/"event-reality-view-demo.mp4")
    encode(sources[1],private/"synchronized-local.mp4")
    save(a.root/"delivery.json",{"blind_queue_cases":cases,"demo_ticks":hi-lo,"retains_three_independent_spaces":True})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","r83","r84","r85","legacy","prior","public"):
        p.add_argument(arg,type=Path)
    run(p.parse_args())
