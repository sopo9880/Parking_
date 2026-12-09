"""Create single-frame plates and selective strictly past/current evidence cards."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from native import CAMS,TIMES,read,save


def tile(path,label,size):
    img = cv.resize(read(path),size,interpolation=cv.INTER_AREA)
    img = cv.copyMakeBorder(img,20,0,0,0,cv.BORDER_CONSTANT,value=(20,25,28))
    cv.putText(img,label,(7,15),cv.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1,cv.LINE_AA)
    return img


def run(native,out):
    out.mkdir(parents=True,exist_ok=True)
    # Current-frame tiles have no per-tile playback or previous-frame overlays.
    # Row labels are target times, not detector scores or historical values.
    for cam in CAMS:
        for i in range(0,len(TIMES),8):
            cards=[tile(native/f"{cam}-{t*2:04d}.png", f"{t:04d}s",(432,243)) for t in TIMES[i:i+8]]
            save(out/f"{cam}-{i//8+1:02d}.png",np.vstack(
                [np.hstack(cards[j:j+2]) for j in range(0,len(cards),2)]))


def past_plate(native,out,cam,t):
    frames=sorted({max(0,t*2-i) for i in (2,1,0)})
    save(out/f"{cam}-{t:04d}.png",np.vstack([
        tile(native/f"{cam}-{k:04d}.png",f"{k/2:07.1f}s"+(" current" if k==t*2 else " earlier"),(720,405))
        for k in frames]))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--past",nargs=2,action="append",metavar=("CAMERA","SECOND"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.past:
        for cam,t in a.past:
            past_plate(a.native,a.out,cam,int(t))
    else:
        run(a.native,a.out)
