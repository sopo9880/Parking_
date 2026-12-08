"""Evaluate the projection code on public KITTI road annotations and a small image subset."""
import argparse
import io
import urllib.request
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np

from collect80 import dump
from reconstruct import image_write

URL="https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"


class HttpRanges(io.RawIOBase):
    CHUNK=2**19

    def __init__(self,url):
        self.url=url
        self.pos=0
        self.cache={}
        with urllib.request.urlopen(urllib.request.Request(url,headers={"Range":"bytes=0-0"}),timeout=12) as response:
            if response.status!=206: raise OSError("Server does not support range reads.")
            self.size=int(response.headers["Content-Range"].split("/")[-1])

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos

    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+offset
        return self.pos

    def read(self,amount=-1):
        end=min(self.size,self.pos+amount) if amount>=0 else self.size
        parts=[]
        while self.pos<end:
            offset=self.pos//self.CHUNK*self.CHUNK
            if offset not in self.cache:
                stop=min(offset+self.CHUNK,self.size)-1
                request=urllib.request.Request(self.url,headers={"Range":f"bytes={offset}-{stop}"})
                with urllib.request.urlopen(request,timeout=15) as response:
                    expected=f"bytes {offset}-{stop}/{self.size}"
                    if response.status!=206 or response.headers["Content-Range"]!=expected:
                        raise OSError("Mismatched HTTP byte range")
                    self.cache[offset]=response.read()
            piece=self.cache[offset][self.pos-offset:end-offset]
            if not piece:raise OSError("Empty HTTP byte range")
            parts.append(piece)
            self.pos+=len(piece)
        return b"".join(parts)


def kitti_project(meta, P):
    h,w,l=map(float,meta[8:11])
    x,y,z=map(float,meta[11:14])
    theta=float(meta[14])
    points=np.asarray([[u,v,q] for v in (0,-h) for u,q in ((-l/2,-w/2),(l/2,-w/2),(l/2,w/2),(-l/2,w/2))])
    R,_=cv.Rodrigues(np.array([0.,theta,0.]))
    xyz=points@R.T+[x,y,z]
    uv=np.column_stack((xyz,np.ones(len(xyz))))@P.T
    if uv[:,2].min()<=0:return None
    return uv[:,:2]/uv[:,2,None]


def iou(a,b):
    ix=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
    return float(ix/max(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-ix,1e-6))


def run(root,weights):
    report={"source":"KITTI official public 3D training annotations, independent road geometry sanity check",
            "selection":"first eligible Car per first six sorted frame IDs, height >=48px, occlusion=0, truncation<=.05"}
    local=root/"images";local.mkdir(exist_ok=False)
    selected=[]
    with zipfile.ZipFile(root/"data_object_calib.zip") as cal,zipfile.ZipFile(root/"data_object_label_2.zip") as labels:
        for label in sorted(labels.namelist()):
            if not label.endswith(".txt"):continue
            ident=Path(label).stem
            rows=[r.split() for r in labels.read(label).decode("ascii").splitlines()]
            chosen=[r for r in rows if r[0]=="Car" and float(r[1])<=.05 and r[2]=="0" and float(r[7])-float(r[5])>=48]
            if not chosen:continue
            P=next(np.asarray(x.split()[1:],float).reshape(3,4) for x in
                   cal.read(f"training/calib/{ident}.txt").decode("ascii").splitlines() if x.startswith("P2:"))
            row=chosen[0]
            uv=kitti_project(row,P)
            if uv is None:continue
            label_box=np.array(row[4:8],float)
            bounds=np.r_[uv.min(axis=0),uv.max(axis=0)]
            selected.append({"frame":ident,"box_label":label_box.tolist(),"known_3d_projected_box":bounds.tolist(),
                             "box_iou_known_projection":iou(label_box,bounds),"uv":uv})
            if len(selected)==6:break
    try:
        if not weights: raise RuntimeError("No local model weights supplied")
        import os
        from ultralytics import YOLO
        os.environ["YOLO_OFFLINE"]="true"
        poses=YOLO(str(weights),task="pose")
        with zipfile.ZipFile(HttpRanges(URL)) as remote:
            for row in selected:
                img=cv.imdecode(np.frombuffer(remote.read(f"training/image_2/{row['frame']}.png"),np.uint8),1)
                result=poses.predict(img,device="cuda",imgsz=640,conf=.20,verbose=False)[0]
                P=np.rint(row["uv"]).astype(int)
                for offset in (0,4):cv.polylines(img,[P[offset:offset+4]],True,(70,214,235),2,cv.LINE_AA)
                for i in range(4):cv.line(img,P[i],P[i+4],(70,214,235),1,cv.LINE_AA)
                cand=result.boxes.xyxy.cpu().numpy()
                ref=np.asarray(row["box_label"])
                best=max(((iou(b,ref),i) for i,b in enumerate(cand)),default=(0.,-1))
                row["pose_box_iou"]=best[0]
                if best[0]>.4 and result.keypoints is not None:
                    pts=result.keypoints.data[best[1]].cpu().numpy()
                    row["model_landmarks_above_035"]=int((pts[:,2]>=.35).sum())
                    for x,y,c in pts:
                        if c>.35:cv.circle(img,(round(x),round(y)),3,(104,234,121),-1)
                image_write(local/f"{row['frame']}.png",img)
        report["images_evaluated"]=len(selected)
    except (OSError,zipfile.BadZipFile,RuntimeError) as e:
        report["image_subset_error"]=str(e)
        report["images_evaluated"]=len(list(local.glob("*.png")))
    for r in selected:r.pop("uv")
    report["data"]=selected
    report["median_known_3d_box_projection_iou"]=float(np.median([r["box_iou_known_projection"] for r in selected]))
    dump(root/"metrics.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path,nargs="?")
    a=p.parse_args();run(a.root,a.weights)
