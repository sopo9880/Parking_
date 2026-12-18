from pathlib import Path
import sys,os,itertools,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path[:0]=[str(ROOT/'split_landmarks'),str(ROOT/'view_change'),str(ROOT/'vehicle_masks')]
import cv2,numpy as np
from data import source,fetch
from estimate import features,matches
from quorum import evidence,choice
from policy import PERMS
S=Path(os.environ['LOCALAPPDATA'])/'ParkingPanelSetGuard20261218'
def freeze(name,x):
 S.mkdir(exist_ok=True);f=S/name;b=(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode();
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return hashlib.sha256(b).hexdigest()
def feature(im):
 h,w=im.shape[:2];v=cv2.resize(im,(640,round(640*h/w)),interpolation=cv2.INTER_AREA);g=cv2.cvtColor(v,cv2.COLOR_BGR2GRAY);return features(cv2.resize(g,(640,400),interpolation=cv2.INTER_AREA),'O')
def main():
 cv2.setNumThreads(1);bs,site=source('site');site=sorted(site,key=lambda r:r['pts']);assert len({r['pts'] for r in site})==166 and all(isinstance(r['pts'],(int,float)) for r in site);assert len({v for r in site for v in r['pixel']})==498;bp,pub=source('public');ids=sorted((r for r in pub if r['source']=='cnr'),key=lambda r:r['pixel'])[:124];assert len({r['pixel'] for r in ids})==124;refs=[[],[],[]];rows={};extra=[]
 def run(q):
    votes=[[evidence(*matches(r,q,True)) for r in them] for them in refs];return [choice(votes)[2],[max(v[1] for v in group) for group in votes]]
 with bs.open('rb') as f:
    for ix in (0,18,36):
        for j,im in enumerate(fetch(f,site[ix])):refs[j].append(feature(im))
    replays=[[run(q) for q in them] for them in refs]
    for ix in range(41,166):
        rows[ix]=[run(feature(im)) for im in fetch(f,site[ix])]
 with bp.open('rb') as f:
    for row in ids:im,=fetch(f,row);extra.append(run(feature(im)))
 out=[]
 for i,ix in enumerate(range(42,166)):
    perm=PERMS[i%6];bad=i%3;other=(bad+1)%3
    for arm in 'NDUR':
        y=[0,1,2];v=rows[ix].copy()
        if arm=='U':v[bad]=extra[i];y[bad]=-1
        elif arm=='D':v[bad]=rows[ix-1][other];y[bad]=other
        elif arm=='R':v[bad]=replays[bad][i%3]
        out.append([arm,[y[j] for j in perm],[v[j] for j in perm],perm.index(bad)])
 h=freeze('private-votes.json',out);freeze('private-seal.json',dict(hash=h,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','policy.py','observe.py')}));print('sealed 496 anonymous packets; no local input printed')
if __name__=='__main__':main()

