"""Prepare six local public images once; no paths, pixels or predictions are in the release."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'zoom_hotspot'))
from hs_io import cases,extra,fixed,SRC,RAW,WEIGHTS,fetch
S=Path(os.environ['LOCALAPPDATA'])/'ParkingWarmShapes20261218'
def main():
 S.mkdir(parents=True,exist_ok=True);rows,bridge,_,dh,_,_=cases();arr=dh['pucpr'][:6];handles=[r for k in extra.SETS for r in extra.picture_list(k)];assert len({r[0] for r in arr})==6
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as fh:
    for i,r in enumerate(arr):
        if r[3]:
            ck,px,im=extra.read(handles[r[1]]);assert ck==bridge[r[1]]['sha'] and px==r[0]
        else:im,=fetch(fh,rows[r[1]])
        h,w=im.shape[:2];side=min(h,w,512);side=side//2*2;hh=side if i%2 else side//2;dy=(h-hh)//2;dx=(w-side)//2;np.save(S/f'{i}.npy',np.ascontiguousarray(im[dy:dy+hh,dx:dx+side]),allow_pickle=False)
 z=fixed(*WEIGHTS['Y']);(S/'weights.txt').write_text(str(z),encoding='utf8');print('six private-local arrays prepared; weights checksum verified')
if __name__=='__main__':main()

