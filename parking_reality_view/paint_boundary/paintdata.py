import sys,json,hashlib,os,struct,zlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,LAB,SRC,put,canonical,sha,group
sys.path.insert(0,str(HERE))
STORE=Path(os.environ.get('PBL01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingPaintBoundary20261218'))
OUT=ROOT/'reports/paint-boundary'
def partitions(rows):
    cam={}
    for i,r in enumerate(rows):
        if r['source'] in ('cnr','pk_camera'):cam.setdefault(group(r),[]).append((r['pixel'],i))
    assert len(cam)==10
    return {g:([i for _,i in sorted(z)[:8]],[i for _,i in sorted(z)[8:16]]) for g,z in sorted(cam.items())}
def enc(a):
    z,h,w=a.shape;return struct.pack('>III',z,h,w)+zlib.compress(np.packbits(a.ravel()).tobytes(),9)
def dec(raw):
    z,h,w=struct.unpack('>III',raw[:12]);return np.unpackbits(np.frombuffer(zlib.decompress(raw[12:]),np.uint8),count=z*h*w).reshape(z,h,w)
def out(g):return STORE/(g+'.bin')
def seal(groups):
    h=hashlib.sha256()
    for g in sorted(groups):h.update(hashlib.sha256(out(g).read_bytes()).digest())
    return h.hexdigest()

