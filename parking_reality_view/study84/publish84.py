"""Package shareable research results, with no original site pixels or latent text paths."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frames82 import VIEWS,image_write,save
from observe83 import load,stream
from playback import encode


def text_copy(path,target):
    doc=path.read_text(encoding="utf-8-sig")
    doc=re.sub(r"(?i)[A-Z]:[\\/](?:Users|GwonHC)[^\s`<>\"]+", "[로컬 경로]",doc)
    target.write_text(doc,encoding="utf-8")


def crop_right(source,out,title,cut=480):
    # Use only the verified software-rendered side. These videos are untextured.
    dest=out.with_suffix(".mp4")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",str(source),"-map_metadata","-1","-an","-vf",
        f"crop=iw-{cut}:ih:{cut}:0","-c:v","libx264","-crf","22","-preset","fast","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(dest)],check=True)
    image=out.with_suffix(".png")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-ss","1","-i",str(dest),"-frames:v","1",str(image)],check=True)
    return dest,image


def caption(img,text):
    im=cv.copyMakeBorder(img,0,24,0,0,cv.BORDER_CONSTANT,value=(18,23,31))
    cv.putText(im,text,(8,img.shape[0]+17),cv.FONT_HERSHEY_SIMPLEX,.45,(202,214,230),1,cv.LINE_AA)
    return im


def chart(path,labels,values,title,y_label):
    fig,ax=plt.subplots(figsize=(7,3.5))
    ax.bar(labels,values,color=("#4da6a1","#608eb5","#d6885c"))
    ax.set_title(title);ax.set_ylabel(y_label);ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    fig.savefig(path,dpi=140)
    plt.close(fig)


def point_cloud_untextured(source,dest):
    header,points=source.read_text(encoding="utf-8").split("end_header",1)
    clean=[x for x in header.splitlines() if not x.startswith("property uchar ")]
    data=[" ".join(t.split()[:3]) for t in points.splitlines() if t.strip()]
    dest.write_text("\n".join(clean+["end_header"]+data)+"\n",encoding="utf-8")


def marker_demo(r,tile,t0,target):
    paths=defaultdict(list)
    for row in stream(r/"tracks/observations.jsonl"):
        if row["tile"]==tile and t0<=row["frame"]<t0+36:
            paths[row["frame"]].append(row)
    tmp=target.with_suffix(".work.mp4")
    v=cv.VideoWriter(str(tmp),cv.VideoWriter_fourcc(*"mp4v"),8,(480,294))
    if not v.isOpened():
        raise IOError("video cannot open")
    for t in range(t0,t0+36):
        image=np.full((270,480,3),(29,22,19),np.uint8)
        for row in paths[t]:
            box=row["box"]
            x1,y1,x2,y2=np.rint(box).astype(int)
            x,y=tuple(np.rint(row["contact"] or [(x1+x2)/2,y2]).astype(int))
            cv.rectangle(image,(x1,y1),(x2,y2),(135,191,128),1)
            cv.circle(image,(x,y),3,(101,211,235),-1)
        image=caption(image,f"R79 archived observations | {t/2:.1f}s | pixel contact proxy")
        for _ in range(4):
            v.write(image)
    v.release()
    encode(tmp,target)
    tmp.unlink()


def r80_map(root,out):
    for tile in VIEWS:
        graph=load(root/"topology"/tile/"graph.json")
        bgr=np.full((270,480,3),(28,23,19),np.uint8)
        nodes={n["id"]:n["center"] for n in graph["lane_nodes"]}
        for e in graph["directed_lane_edges"]:
            p,q=nodes[e["from"]],nodes[e["to"]]
            cv.arrowedLine(bgr,tuple(p),tuple(q),(153,169,84),1)
        for record in graph["slots"]:
            pos=np.rint(record["center"]).astype(int)
            cv.circle(bgr,tuple(pos),6,(96,202,190),2)
        image_write(out/f"{tile}-graph.png",caption(bgr,"R80 generated graph | reconstructed from archived node coordinates"))


def annual(args,n,target):
    target.mkdir(parents=True,exist_ok=True)
    local=args.cache/f"ParkingRealityView{n}"
    if n in (75,76):
        folders={75:("occlusion_ownership_75_01","RESEARCH_75_OCCLUSION_AND_OWNERSHIP_ko.md"),
                 76:("independent_generalization_76_01","RESEARCH_76_GENERALIZATION_AUDIT_ko.md")}
        source,name=folders[n]
        text_copy(args.legacy/source/name,target/"report.md")
        (target/"README.md").write_text(f"# 연구 {n}\n\n[보관 연구 보고서](report.md)\n\n보관 보고서에 실험 구성과 지표가 있습니다. 현장 원본은 로컬 보관입니다.\n",encoding="utf-8")
        return
    report=Path("parking_reality_view")/f"study{n}"/"README.md"
    if n==77:
        report=Path("parking_reality_view/README.md")
    text_copy(report,target/"report.md")
    repro=Path("parking_reality_view")/f"study{n}"/"REPRODUCE.md"
    if repro.is_file():
        text_copy(repro,target/"REPRODUCE.md")
    if n==84:
        text_copy(report.with_name("DETECTION_AUDIT.md"),target/"DETECTION_AUDIT.md")
        doc=(target/"report.md").read_text(encoding="utf-8")
        (target/"report.md").write_text(doc.replace("../reports/README.md","../README.md").replace(
            "../ARTIFACT_PUBLICATION_ko.md","../../ARTIFACT_PUBLICATION_ko.md"),encoding="utf-8")
    doc=(target/"report.md").read_text(encoding="utf-8")
    (target/"report.md").write_text(doc.replace("IMG_8568.MOV","source.mov"),encoding="utf-8")
    assets=[]
    if n==77:
        r=load(local/"study77-original/metrics.json")
        safe={k:r[k] for k in ("study","coordinate_system","global_geometry","confirmed_slots","opencv","elapsed_seconds")}
        safe["resolution"]=[r["source"]["source_width"],r["source"]["source_height"]]
        safe["decoded_sample_count"]=len(r["source"]["decoded_seconds"])
        safe["requested_samples"]=r["stages"]["requested_samples"] if "requested_samples" in r["stages"] else 61
        save(target/"metrics.json",safe)
        chart(target/"sample-audit.png",["Requested","Decoded"],[safe["requested_samples"],safe["decoded_sample_count"]],
              "Study 77 frame extraction","Frames")
    if n==78:
        d=load(local/"analysis/validation-summary.json")
        val={k:q["held_out_temporal_comparison"] for k,q in d.items() if k in VIEWS}
        save(target/"metrics.json",val)
        chart(target/"temporal-floor-iou.png",list(val),[q["D_floor_iou"] for q in val.values()],
              "Study 78 temporal floor candidate agreement","IoU")
        for tile in VIEWS:
            src=local/"analysis/validation/val1"/tile/"reconstruction.npz"
            with np.load(src) as data:
                mask=data["fused_floor"].astype(np.uint8)*255
                image_write(target/f"{tile}-floor-candidate-mask.png",mask)
    if n==79:
        meta=load(local/"viewer/playback-metrics.json")
        save(target/"metrics.json",meta)
        for tile in VIEWS:
            point_cloud_untextured(local/"viewer"/tile/"relative-cloud.ply",target/f"{tile}-experimental-cloud.ply")
            marker_demo(local,tile,round(meta[tile]["demo_start_seconds"]*2),target/f"{tile}-observations.mp4")
    if n==80:
        r80_map(local,target)
        old=load(local/"topology/metrics.json")["views"]
        summary={t:{k:x[k] for k in ("slot_candidates","lane_nodes","directed_edges") if k in x} for t,x in old.items()}
        save(target/"metrics.json",summary)
    if n==81:
        x=load(local/"historical/metrics.json")
        save(target/"metrics.json",{t:{m:v["counts"][m] for m in ("A","B80","F")} for t,v in x["views"].items()})
        shutil.copyfile(local/"viewer-final/historical-errors.png",target/"count-errors.png")
    if n==82:
        x=load(local/"metrics.json")
        save(target/"metrics.json",{t:{m:v["all"][m] for m in ("r81","v8m","v8m_r77_480","v26m")} for t,v in x["on_site_holdout"].items()})
        shutil.copyfile(local/"viewer-final/count-errors.png",target/"count-errors.png")
    if n==83:
        x=load(local/"metrics.json")
        save(target/"metrics.json",{t:{"count_metrics":v["count_metrics"],"map_counts":x["space"]["views"][t]["maps"]}
                                    for t,v in x["views"].items()})
        shutil.copyfile(local/"reality-view/count-errors.png",target/"count-errors.png")
    if n in (81,82,83,84):
        where=(args.root/"viewer") if n==84 else local/("reality-view" if n==83 else "viewer-final")
        for tile in VIEWS:
            p=where/tile
            crop_right(p/"synchronized.mp4",target/f"{tile}-synchronized-3D","model-only synchronized replay")
            if n in (83,84):
                fn="orbit.mp4" if n==83 else "rotation.mp4"
                shutil.copyfile(p/fn,target/f"{tile}-orbit.mp4")
                geo="offline.obj" if n==83 else "progressive-final.obj"
                shutil.copyfile(p/geo,target/f"{tile}-functional.obj")
            if n==84:
                crop_right(p/"map-learning.mp4",target/f"{tile}-map-learning","actual causal map replays")
                for q in sorted((p/"snapshots").glob("t-*.png")):
                    canvas=cv.imdecode(np.fromfile(q,np.uint8),cv.IMREAD_COLOR)
                    image_write(target/f"{tile}-{q.name}",canvas[:,480:])
    if n==84:
        m=load(args.root/"replay/metrics.json")
        v={t:{k:q[k] for k in ("counts_common_56","init_common_counts","snapshots","transition_counts",
                               "first_usable_tick","max_stable_center_drift_px","issued_clearances",
                               "map_update_ms_p50_p95_p99","sample_process_ms_p50_p95_p99","wall_seconds")}
           for t,q in m["views"].items()}
        full=load(args.root/"metrics.json")
        audit=full["detector_reproducibility"]["views"]
        stress=full["appearance_synthetic"]
        clean={"camera_results":v,
            "reproducibility":{k:{key:x for key,x in row.items() if key!="non_matching_count_samples"}
                               for k,row in audit.items()},
            "batch_only_control":full["batch_only_control"],
            "synthetic":{"cases":stress["cases"],"prior_audited_score_differences":stress["prior_audited_score_differences"],
                         "appearance_enabled":{k:x["scores"] for k,x in stress["appearance_enabled"].items()}},
            "post_hoc":{k:{key:x for key,x in row.items() if key!="R82_vs_R83_case_reasons"}
                        for k,row in full["post_hoc_and_visual_audit"].items()},
            "direct_detection_dropout":{k:{n:row[n] for n in ("cases","aggregate")}
                         for k,row in full.get("field_dropout",{}).get("views",{}).items()},
            "browser":full.get("browser"),"field_detection_and_identity_ground_truth":None}
        save(target/"metrics.json",clean)
        for file in ("count-errors.png","viewer-screen-public.png","initialization.png","audit.pdf"):
            if (args.root/file).is_file():
                shutil.copyfile(args.root/file,target/file)
    listing=["[보고서](report.md)"]
    for p in sorted(target.iterdir()):
        if p.name not in ("README.md","report.md"):
            listing.append(f"[{p.stem} · {p.suffix[1:].upper()}]({p.name})")
    appendix="동시 재생 자료의 게시본은 같은 시각의 기능적 공간 화면으로 구성했습니다. 현장 CCTV 화면과 전체 검수 자료는 로컬에 보관합니다."
    (target/"README.md").write_text(f"# Parking Reality View 연구 {n}\n\n"+appendix+"\n\n"+
                                   "\n".join("- "+x for x in listing)+"\n",encoding="utf-8")


def main(a):
    a.publish.mkdir(parents=True,exist_ok=True)
    for n in range(75,85):
        annual(a,n,a.publish/f"study{n}")
        print(f"GitHub package: study {n}",flush=True)
    page="# Parking Reality View 연구 산출물\n\n연구 번호별로 보고서, 재현 가능한 지표와 시각 결과를 확인할 수 있습니다. 원본 영상과 차량 검수 자료는 로컬에 보관합니다.\n\n"
    page+="\n".join(f"- [연구 {n}](study{n}/README.md)" for n in range(75,85))+"\n"
    (a.publish/"README.md").write_text(page,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","legacy","root","publish"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
