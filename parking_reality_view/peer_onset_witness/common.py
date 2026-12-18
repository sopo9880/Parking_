from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,sys,os
P=Path(__file__).resolve().parent;V=P.parent;O=V/'reports/peer-onset-witness';C=Path(os.environ['LOCALAPPDATA'])/'ParkingPeerOnsetPON01'
sys.path.insert(0,str(V/'peer_blackout'))
from freeze import TRIOS,links_for,models,get_frames
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
    ff=get_frames();days=sorted(ff['test_days']);assert len(days)==8 and len(ff['fit_days'])==15 and max(ff['fit_days'])<days[0];src=defaultdict(dict)
    for k,v in ff['cameras'].items():
        for z in v['frames']:
            if z['day'] in days:
                t=z['minute'];d=src[int(k),z['day']];assert t not in d;d[t]={i for i,_ in z['hits']}
    return models(),src,days
def refs(model):
    sys.path.insert(0,str(V/'clock_geometry'));from parking_refs import load,match
    boxes,labels=load();maps={}
    for tri in TRIOS:
        for ck,l in model['-'.join(map(str,tri))]['locations'].items():
            maps[int(ck)]=match(l,boxes[int(ck)])[:2]
    return maps,labels
