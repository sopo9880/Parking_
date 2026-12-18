from pathlib import Path
from collections import defaultdict
import os,sys,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,put,canonical,SRC,RAW
from data import fixed,fetch
STORE=Path(os.environ.get('IMW01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingMidframeWitness20261218'));OUT=ROOT/'reports'/'midframe-witness'
def sha(b):return hashlib.sha256(b).hexdigest()
def split():
    rows=inventory();gp=defaultdict(lambda:defaultdict(list));used=set();out={};tails={}
    for i,r in enumerate(rows):
        if r['source']=='cnr':
            g,day,minute=r['key'].split('/')
            if g in '23456789':gp['cam'+g][day].append((int(minute),i))
    for g,ds in sorted(gp.items()):
        assert len(ds)==8;blocks=[];left=0
        for _,vv in sorted(ds.items()):
            seg=[];last=None
            for minute,i in sorted(vv):
                if last is not None and not (0<minute-last<=30):left+=len(seg);seg=[]
                seg.append(i);last=minute
                if len(seg)==5:
                    for j in seg:assert rows[j]['pixel'] not in used;used.add(rows[j]['pixel'])
                    blocks.append(seg);seg=[]
            left+=len(seg)
        out[g]=blocks;tails[g]=left
    assert len(out)==8
    return rows,out,tails

