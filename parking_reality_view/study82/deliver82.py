"""Publish offline site evaluation figures, synchronized clips and functional space."""
import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from delivery81 import GROUPS,draw,pack
from playback import encode
from detect82 import ARMS,NEURAL,variant
from frames82 import DEMO,DEMO_END,VIEWS,frame_file,image_read,image_write,save
from restore82 import NeuralRestore
from score82 import hist_data,rows

NAMES={"top_left":"좌상","bottom_left":"좌하","bottom_right":"우하"}
GALLERY=("r81","native","contrast","glare","bicubic2","bicubic4","lanczos2","lanczos4",
         "esr2","esr4","swin4","basicvsr","temporal_denoise","temporal_sr","sahi_overlap","esr2_sahi",
         "v8m","v26s","v26m","rtdetr")


def load(path):
    return json.loads(path.read_bytes())


def annotate(im,boxes,caption):
    result=cv.resize(im,(480,270))
    for hit in boxes:
        x,y,u,v=np.rint(hit["box"]).astype(int)
        c=(211,213,89) if hit.get("evidence") in ("full",None) else (115,171,249)
        cv.rectangle(result,(x,y),(u,v),c,1,cv.LINE_AA)
        cv.putText(result,f"{hit['score']:.2f}",(x,max(10,y-3)),cv.FONT_HERSHEY_SIMPLEX,.32,c,1,cv.LINE_AA)
    return heading(result,caption)


def heading(im,caption):
    out=cv.copyMakeBorder(im,0,24,0,0,cv.BORDER_CONSTANT,value=(20,25,34))
    cv.putText(out,caption,(9,im.shape[0]+17),cv.FONT_HERSHEY_SIMPLEX,.46,(217,230,238),1,cv.LINE_AA)
    return out


def plot(root,out):
    data=load(root/"count-timeseries.json")
    fig,axs=plt.subplots(3,2,figsize=(13,8),sharex=True)
    styles=(("R81_direct_frozen","R81 direct","#ad6c73"),("v8m","R82 v8m native","#285697"),
            ("v26m","R82 v26m native","#109782"),("sahi_overlap","R82 SAHI x2","#8c70bf"),
            ("esr2","R82 Real-ESRGAN x2","#de9c36"))
    for i,tile in enumerate(VIEWS):
        t=np.asarray(data[tile]["t"])/120
        truth=np.asarray(data[tile]["truth"])
        a,b=axs[i]
        a.plot(t,truth,color="#242831",linestyle="dotted",marker=".",label="Historical reference")
        b.axhline(0,color="#242831",alpha=.55,linewidth=.8)
        for k,label,color in styles:
            values=np.asarray(data[tile]["counts"][k])
            a.plot(t,values,color=color,linewidth=.9,alpha=.8,label=label)
            b.plot(t,values-truth,color=color,linewidth=.9,alpha=.8)
        a.set_ylabel(tile.replace("_"," ").title())
        for ax in (a,b):
            ax.grid(alpha=.19)
    axs[0,0].set_title("Direct panel counts")
    axs[0,1].set_title("Signed error versus historical reference")
    for ax in axs[-1]:
        ax.set_xlabel("Source minute")
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=9)
    fig.tight_layout(rect=(0,.095,1,1))
    fig.savefig(out/"count-errors.png",dpi=145)
    fig.savefig(out/"count-errors.svg")
    plt.close(fig)


def read_cached(root,method,t,tile):
    path=root/"sweep"/method/f"{tile}-{t}.png"
    if method=="basicvsr":
        path=root/"basic-final"/f"{tile}-{t}.png"
    return image_read(path)


def make_comparison(root,output,methods):
    t=DEMO
    for tile in VIEWS:
        image_dir=output/tile
        image_dir.mkdir(exist_ok=True)
        raw=methods["v26m"][1][tile][t]
        reference=min(raw,key=lambda b:abs((b["box"][0]+b["box"][2])/2-240)
                      +abs((b["box"][1]+b["box"][3])/2-120)) if raw else {"box":[170,65,270,150]}
        x,y,u,v=reference["box"]
        cx=int((x+u)*.5)
        cy=int((y+v)*.5)
        x0,y0=min(max(cx-66,0),348),min(max(cy-40,0),190)
        card_rows=[]
        chosen=load(root/"basic-eval/metrics.json") if (root/"basic-eval/metrics.json").is_file() else {}
        for method in GALLERY:
            im=read_cached(root,method,t,tile)
            boxes=chosen.get("detections",{}).get(tile,{}).get(str(t),[]) if method=="basicvsr" else methods[method][1][tile][t]
            det=annotate(im,boxes,f"{method} | {len(boxes)} candidates")
            image_write(image_dir/f"{method}.png",det)
            h,w=im.shape[:2]
            crop=im[round(y0*h/270):round((y0+80)*h/270),round(x0*w/480):round((x0+132)*w/480)]
            card_rows.append(heading(cv.resize(crop,(264,160)),method))
        composite=np.vstack([np.hstack(card_rows[i:i+4]) for i in range(0,len(card_rows),4)])
        image_write(image_dir/"zoom-comparison.png",composite)
        if (root/"structure"/f"{tile}-native-background.png").is_file():
            for kind in ("r77","native"):
                for suffix in ("background","line-proxies"):
                    src=root/"structure"/f"{tile}-{kind}-{suffix}.png"
                    shutil.copyfile(src,image_dir/src.name)


def functional(root,r81,out,methods):
    metrics=load(root/"metrics.json")
    historical=load(r81/"historical/historical-points.json")
    payload={}
    for tile in VIEWS:
        folder=out/tile
        graph=load(r81/"lifecycle"/tile/"graph.json")
        with np.load(r81/"lifecycle"/tile/"structure.npz") as arr:
            mask=cv.resize(arr["structure"].astype(np.uint8),(24,14),interpolation=cv.INTER_AREA)
        shutil.copyfile(r81/"viewer-final"/tile/"cctv.mp4",folder/"cctv.mp4")
        new=rows(root/"full-v26m"/f"{tile}.jsonl")
        original=rows(r81/"lifecycle"/tile/"stream.jsonl")
        alternative_path=root/"full-v8m"/f"{tile}.jsonl"
        alt=rows(alternative_path) if (root/"full-v8m/metrics.json").is_file() else new
        n=load(r81/"lifecycle"/tile/"counts.json")["B80"]
        modes={
            "F":[[list(map(pack,r["F"][g])) for g in GROUPS] for r in new],
            "F_RAW":[[list(map(pack,r["F"][g])) for g in GROUPS] for r in original],
            "V8M":[[list(map(pack,r["F"][g])) for g in GROUPS] for r in alt]}
        events={"F":[r for r in rows(root/"full-v26m"/f"{tile}-transitions.jsonl") if r.get("to")=="EXITED"],
                "F_RAW":[r for r in rows(r81/"lifecycle"/tile/"transitions-F.jsonl") if r.get("to")=="EXITED"]}
        events["V8M"]=[r for r in rows(root/"full-v8m"/f"{tile}-transitions.jsonl") if r.get("to")=="EXITED"] if alt is not new else events["F"]
        h=historical[tile]
        native_legacy={t:[d.get("OCCUPIED",0),d.get("EMPTY",0),sum(v for s,v in d.items() if s not in ("OCCUPIED","EMPTY"))]
                       for t,d in metrics["on_site_holdout"][tile]["legacy_full_scope"].get("counts",{}).items()}
        payload[tile]=dict(v=modes,events=events,graph=graph,occlusion=mask.tolist(),b80=n,demo=DEMO,
                            direct={"F":[len(r["direct"]) for r in new],"V8M":[len(r["direct"]) for r in alt],"F_RAW":[]},
                            historical={r["tick"]:r["truth"] for r in h["historical"]},
                            legacy=h["legacy_raw"],legacySlots=native_legacy or h["legacy_state_per_frame"])
        render_sync(root,folder,tile,alt,methods,modes,graph,n,"YOLOv8m" if alt is not new else "YOLO26m-seg","V8M")
    template=(Path(__file__).resolve().parents[1]/"study81"/"viewer81.html").read_text(encoding="utf-8")
    template=template.replace("연구 81 · CCTV별","연구 82 · CCTV별").replace("연구 81</title>","연구 82</title>")
    template=template.replace("연구 81 F · 동일 검출 입력","연구 82 YOLO26m-seg + 생애주기").replace(
                              "연구 81 F RAW · 초기 직접 검출 추가","연구 81 F · 이전 조건")
    template=template.replace("card(\"이탈 후보\",groups[3].length,\"edge\")+",
                              "card(\"이탈 후보\",groups[3].length,\"edge\")+card(\"연구 82 직접 검출\",(data.direct[mode()][tick]??\"—\"))+")
    template=template.replace('<select id="mode">','<select id="mode"><option value="V8M">연구 82 YOLOv8m + 생애주기</option>')
    template=template.replace('<button id="reset">시점 초기화</button>',
                              '<button id="reset">시점 초기화</button><a class="button" href="restoration.html">복원·검출 비교</a>')
    (out/"index.html").write_text(template.replace("__PAYLOAD__",json.dumps(payload,separators=(",",":"))),encoding="utf-8")


def render_sync(root,folder,tile,new,methods,modes,graph,b80,detector,mode):
    pixel=folder/"observed-working.mp4"
    compared=folder/"detection-working.mp4"
    a=cv.VideoWriter(str(pixel),cv.VideoWriter_fourcc(*"mp4v"),8,(960,300))
    b=cv.VideoWriter(str(compared),cv.VideoWriter_fourcc(*"mp4v"),8,(960,294))
    if not a.isOpened() or not b.isOpened():
        raise OSError("Output encoder unavailable")
    path=root/"frames"
    trail={}
    try:
        for t in range(DEMO,DEMO_END):
            src=image_read(frame_file(path,t,"r77",tile))
            native=image_read(frame_file(path,t,"native",tile))
            overlay=draw(src,modes[mode][t],graph,t,b80[t],trail)
            first=annotate(src,methods["r81"][1][tile][t],f"R81 direct | {t/2:.1f}s")
            second=annotate(native,new[t]["direct"],f"R82 {detector} | native source")
            for _ in range(4):
                a.write(overlay)
                b.write(np.hstack((first,second)))
    finally:
        a.release()
        b.release()
    encode(pixel,folder/"synchronized.mp4")
    encode(compared,folder/"detections.mp4")
    pixel.unlink()
    compared.unlink()


def restored_video(root,out,methods,a):
    if not a:
        return
    start=perf_counter()
    net=NeuralRestore(root/"weights"/NEURAL["esr2"])
    for tile in VIEWS:
        dest=out/tile/"restoration-working.mp4"
        writer=cv.VideoWriter(str(dest),cv.VideoWriter_fourcc(*"mp4v"),8,(960,588))
        if not writer.isOpened():
            raise OSError("Restoration MP4 encoder")
        try:
            for t in range(DEMO,DEMO+16):
                raw=image_read(frame_file(root/"frames",t,"r77",tile))
                native=image_read(frame_file(root/"frames",t,"native",tile))
                esr=net(raw)
                state=methods["esr2_sahi"][1][tile][t]
                col1=annotate(raw,methods["r81"][1][tile][t],f"R81 480 | {t/2:.1f}s")
                col2=annotate(native,methods["v8m"][1][tile][t],"YOLOv8m | direct native")
                col3=annotate(esr,methods["esr2"][1][tile][t],"Real-ESRGAN x2 | test detections")
                col4=annotate(esr,state,"Real-ESRGAN x2 + SAHI | test detections")
                display=np.vstack((np.hstack((col1,col2)),np.hstack((col3,col4))))
                for _ in range(4):
                    writer.write(display)
        finally:
            writer.release()
        encode(dest,out/tile/"restoration.mp4")
        dest.unlink()
    print(f"Restoration demos | {perf_counter()-start:.1f}s",flush=True)


def gallery(out):
    segments=[]
    for tile in VIEWS:
        views="".join(f'<figure><img loading="lazy" src="{tile}/{m}.png" alt="{m}"><figcaption>{m}</figcaption></figure>'
                      for m in GALLERY)
        video="".join(f'<video controls preload="metadata" src="{tile}/{name}.mp4"></video>'
                      for name in ("detections","restoration","all-restoration","all-detections") if (out/tile/f"{name}.mp4").is_file())
        segments.append(f'<section id="{tile}"><h2>{NAMES[tile]} CCTV</h2><div class="clips">{video}</div>'
                        f'<h3>동일 위치 확대</h3><img class="zoom" src="{tile}/zoom-comparison.png" alt="동일 위치 확대 비교">'
                        f'<h3>프레임별 검출</h3><div class="gallery">{views}</div></section>')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>연구 82 · 복원과 검출</title><style>
*{box-sizing:border-box}body{background:#111923;color:#e5edf4;font:16px system-ui;max-width:1280px;margin:auto;padding:26px}p{color:#b9c8d8}a{color:#8fddd2}
img,video{width:100%;display:block;border:1px solid #344459;border-radius:5px}section{margin-top:40px}figure{margin:0;background:#192735;padding:6px}
figcaption{padding:4px 2px} .gallery,.clips{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
@media(max-width:720px){.gallery,.clips{grid-template-columns:1fr}body{padding:12px}}</style>
<h1>영상 복원과 차량 검출</h1><p>같은 시각과 위치에서 비교합니다. 초해상도에만 나타난 차량은 검토 후보입니다.</p>
<nav><a href="index.html">기능적 공간</a> · <a href="#top_left">좌상</a> · <a href="#bottom_left">좌하</a> · <a href="#bottom_right">우하</a> · <a href="count-errors.svg">카운팅 오차</a></nav>'''
    (out/"restoration.html").write_text(page+"".join(segments),encoding="utf-8")


def add_comparison(root,out):
    for tile in VIEWS:
        for name in ("all-restoration.mp4","all-detections.mp4"):
            src=root/"comparison-clips"/tile/name
            if src.is_file():
                shutil.copyfile(src,out/tile/name)
    gallery(out)


def main(a):
    if a.comparison_only:
        add_comparison(a.root,a.out)
        return
    a.out.mkdir(parents=True,exist_ok=False)
    methods=hist_data([a.root/"sweep"])
    plot(a.root,a.out)
    make_comparison(a.root,a.out,methods)
    functional(a.root,a.r81,a.out,methods)
    restored_video(a.root,a.out,methods,a.restoration_video)
    add_comparison(a.root,a.out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","r81","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--restoration-video",action="store_true")
    p.add_argument("--comparison-only",action="store_true")
    main(p.parse_args())
