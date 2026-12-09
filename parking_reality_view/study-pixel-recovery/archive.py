"""Verify the sealed detector archive and read only selected native monitor frames."""
from bisect import bisect_left, bisect_right
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE/"study-partial-count"))
from native import CAMS, SIZE, projection


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def save(path, payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


class Cache:
    def __init__(self, root):
        self.path=root/"aisle"
        integrated=self.path/"integration"
        seal=read(integrated/"field-seal.json")
        actual={name:digest(self.path/name) for name in seal["frozen_input_files"]}
        if actual!=seal["frozen_input_files"]:
            raise ValueError("The saved detector cache does not match the integration seal")
        self.config=read(self.path/"capture.json")
        self.gray=np.load(self.path/"gray.npy",mmap_mode="r")
        self.rows={t:(i,boxes) for i,(t,boxes) in enumerate(
            json.loads(line) for line in (self.path/"detections.jsonl").read_text(encoding="utf-8").splitlines())}
        if list(self.rows)!=[t for t in range(12301) if t%2==0 or t%5==0] or len(self.rows)!=len(self.gray):
            raise ValueError("Incomplete shared 2 and 5 FPS detector and gray cache")
        self.full={}
        self.meta={}
        for fps in (2,5):
            name=f"{fps}fps_fixed_map_retrospective_guard"
            path=integrated/(name+".json")
            if digest(path)!=seal["outputs"][name]:
                raise ValueError("Archived tracking replay seal mismatch")
            run=read(path)
            self.full[fps]=run["tracks"]
            self.meta[fps]=run["aisle_tracks"]
        package=root/"causal-link-stage2-package"
        old=read(package/"features-local.json")
        self.frozen=old["paths"]
        frozen_manager=root/"causal-auto"/"2fps"
        if (len(self.frozen)!=173 or old["metrics"]["cache_id"]!=actual["detections.jsonl"] or
            digest(frozen_manager/"replay.json")!=old["metrics"]["baseline_id"]):
            raise ValueError("The 173 moving tracks do not match the frozen inputs")
        self.paths={2:self.frozen,5:{f"{cam}:{row['id']}":row["path"]
                                   for cam,tracks in self.full[5].items() for row in tracks}}
        self.provenance=actual


def clips(root, settings):
    records=read(root/"simultaneous-review"/"work-three-view-sealed.json")["records"]
    windows=[]
    for row in records:
        if row["continuity"]!="extension":
            continue
        windows.append((row["first_s"]-1,max(row["witness"])+2,"work"))
    if len(windows)!=5:
        raise ValueError("Expected five Work reference windows")
    windows.extend((a,b,"control") for a,b in settings["controls_s"])
    merged=[]
    for start,end,group in sorted(windows):
        if merged and start<=merged[-1][1]:
            a,b,prior=merged.pop()
            if group!=prior:
                raise ValueError("Control and reference windows overlap")
            merged.append((a,max(end,b),group))
        else:
            merged.append((start,end,group))
    return merged


class Source:
    def __init__(self, video, monitor, cache):
        data=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
            "-show_packets","-show_streams","-show_entries","packet=pts_time:stream=width,height,avg_frame_rate",
            "-of","json",str(video)]))
        stream=data["streams"][0]
        self.width,self.height=stream["width"],stream["height"]
        num,den=map(int,stream["avg_frame_rate"].split("/"))
        self.native_fps=num/den
        self.stamps=sorted(float(x["pts_time"]) for x in data["packets"])
        self.cache=cache
        self.anchor={bisect_right(self.stamps,t/10+1e-8)-1:t for t in cache.rows}
        if len(self.anchor)!=len(cache.rows) or max(t/10-self.stamps[i] for i,t in self.anchor.items())>.04:
            raise ValueError("Archive timestamp grid and source do not agree")
        self.transforms=projection(read(monitor)["monitor_grid"]["grid_xy"],self.width,self.height)
        self.video=video
        self.source_frames=0
        self.overlap_frames=0
        self.maximum_gray_mae=0.

    def sample(self,start,end,stride,logpath):
        begin=bisect_left(self.stamps,start-.04)
        stop=bisect_right(self.stamps,end)
        indices=[i for i in range(begin,stop) if i%stride==0 or i in self.anchor]
        seek=max(0,int(start)-1)
        offset=bisect_left(self.stamps,seek)
        n0,n1=begin-offset,stop-1-offset
        runs=[]
        previous={}
        for i in indices:
            if not i%stride:
                continue
            n=i-offset
            key=n%30
            old=previous.get(key)
            if old is not None and runs[old][1]+30==n:
                runs[old][1]=n
            else:
                previous[key]=len(runs)
                runs.append([n,n])
        extra="".join(f"+between(n,{a},{b})*eq(mod(n,30),{a%30})" for a,b in runs)
        expr=f"between(n,{n0},{n1})*(eq(mod(n+{offset},{stride}),0){extra})"
        vf=f"select='{expr}',hwdownload,format=p010le,showinfo,format=bgr24"
        command=["ffmpeg","-nostdin","-v","info","-copyts","-ss",str(seek),
                 "-hwaccel","cuda","-hwaccel_output_format","cuda","-i",str(self.video),
                 "-an","-filter_threads","2","-vf",vf,"-fps_mode","passthrough",
                 "-frames:v",str(len(indices)),"-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
        size=self.width*self.height*3
        with logpath.open("wb") as log, subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log) as process:
            try:
                for i in indices:
                    payload=process.stdout.read(size)
                    if len(payload)!=size:
                        raise OSError("Short native video segment")
                    frame=np.frombuffer(payload,np.uint8).reshape(self.height,self.width,3)
                    self.source_frames+=1
                    tick=self.anchor.get(i)
                    original=[]
                    for c,matrix in enumerate(self.transforms):
                        panel=cv.warpPerspective(frame,matrix,SIZE)
                        if tick is not None:
                            cached=self.cache.gray[self.cache.rows[tick][0],c]
                            gray=cv.cvtColor(cv.resize(panel,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                            error=float(np.abs(gray.astype(np.int16)-cached).mean())
                            self.maximum_gray_mae=max(self.maximum_gray_mae,error)
                            if error>.05:
                                raise ValueError("Native source does not reproduce the archived sample")
                            self.overlap_frames+=1
                        original.append(cv.cvtColor(panel,cv.COLOR_BGR2GRAY))
                    yield self.stamps[i],tick,original
                if process.wait():
                    raise OSError("Native video extraction failed")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        published=[float(x) for x in re.findall(r"pts_time:([0-9.eE+-]+)",logpath.read_text(errors="replace"))]
        if len(published)<len(indices) or any(abs(a-self.stamps[i])>.006 for a,i in zip(published,indices)):
            raise ValueError("Extracted native video PTS and archived grid disagree")
