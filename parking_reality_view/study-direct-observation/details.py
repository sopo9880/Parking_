"""Extract local native-video frame sequences at declared image-only windows."""
import argparse,json,subprocess
from pathlib import Path
import cv2 as cv
import numpy as np
from pixels import CAMS,grid,tile,write


def region(grid,k):
    i,j=((0,0),(1,0),(1,1))[k]
    pts=np.float32([grid[i,j],grid[i,j+1],grid[i+1,j+1],grid[i+1,j]])
    dest=np.float32([[-4.8,-6.75],[244.8,-6.75],[244.8,137.7],[-4.8,137.7]])
    return cv.getPerspectiveTransform(pts,dest)


def native(video,start,num,hz):
    seek=f"{start:.3f}"
    command=["ffmpeg","-nostdin","-v","error","-hwaccel","cuda","-hwaccel_output_format","cuda","-ss",seek,"-i",str(video),
       "-vf",f"hwdownload,format=p010le,fps={hz}:start_time=0,scale=960:540,format=gray",
       "-frames:v",str(num),"-f","rawvideo","pipe:1"]
    count=960*540
    with subprocess.Popen(command,stdout=subprocess.PIPE) as p:
        for _ in range(num):
            d=p.stdout.read(count)
            if not d:
                break
            if len(d)!=count:
                raise OSError("Frame boundary")
            yield np.frombuffer(d,np.uint8).reshape(540,960)
        if p.wait():
            raise OSError("FFmpeg native image extraction failed")


def run(a):
    mapping=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    r=[region(mapping,i) for i in range(3)]
    a.out.mkdir(parents=True,exist_ok=True)
    for job in json.loads(a.windows.read_bytes()):
        c,start,end=job[:3]
        k=CAMS.index(c)
        hz=job[3] if len(job)>3 else 1
        num=round((end-start)*hz)+1
        n=0
        cards=[]
        for n,image in enumerate(native(a.video,start,num,hz),1):
            cut=cv.warpPerspective(image,r[k],(240,135))
            cards.append(tile(cut,f"{start+(n-1)/hz:07.2f}s",164 if hz==1 else 184,93 if hz==1 else 103))
        if not cards:
            raise ValueError(job)
        for i in range(0,len(cards),36):
            write(a.out/f"{c}-{start:g}-{i//36}.png",grid(cards[i:i+36],6))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("video","monitor","windows","out"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
