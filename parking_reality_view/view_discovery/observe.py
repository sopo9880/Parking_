from pathlib import Path
import sys,os,hashlib,json,itertools
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R/'stable_landmark'),str(R/'view_slot'),str(R/'view_change'),str(R/'vehicle_masks'),str(R/'split_landmarks')]
from sl_io import cohorts
from slot import describe
from estimate import features
from data import source,fetch
from quorum import evidence
from cluster import *
import cv2
S=Path(os.environ['LOCALAPPDATA'])/'ParkingViewDiscovery20261218'
def pack(im):
 grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);g=describe(grey)[0];return g,features(cv2.resize(grey,(640,400),interpolation=cv2.INTER_AREA),'O')
def pair(x,y):
 pa,da=x;pb,db=y
 if da is None or db is None or len(da)<2 or len(db)<2:return False
 bf=cv2.BFMatcher(cv2.NORM_HAMMING);ab={(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(da,db,k=2) if m.distance<.77*n.distance};ba={(m.trainIdx,m.queryIdx) for m,n in bf.knnMatch(db,da,k=2) if m.distance<.77*n.distance};q=sorted(ab&ba)
 if not q:return False
 ix,iy=np.array(q).T;a,b=pa[ix],pb[iy];return min(*evidence(a,b)[2:],*evidence(b,a)[2:])>=2
def wr(n,obj):
 S.mkdir(exist_ok=True);f=S/n;b=(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode();
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return hashlib.sha256(b).hexdigest()
def main():
 cv2.setNumThreads(1);_,co=cohorts();bp,pr=source('public');bs,sr=source('site');sr=sorted(sr,key=lambda r:r['pts']);idx=np.linspace(0,len(sr)-1,12).astype(int);obs={};sets={}
 with bp.open('rb') as f:
    for g in ('cam2','cam3','cam4','cam5','cam6','cam7','cam8','cam9'):
        sets[g]=[]
        for j in co[g][0]:
            r=pr[j];im,=fetch(f,r);digest=r['pixel'];sets[g].append(digest);obs[digest]=pack(im)
 with bs.open('rb') as f:
    for j in idx:
        row=sr[j]
        for k,im in enumerate(fetch(f,row)):
            digest=row['pixel'][k];sets.setdefault('panel'+str(k),[]).append(digest);obs[digest]=pack(im)
 assert len(obs)==132 and all(len(v)==12 for v in sets.values());cache={};raw=[]
 for tag,bank in [('public-A',['cam2','cam4','cam6','cam8']),('public-B',['cam3','cam5','cam7','cam9']),('archive',['panel0','panel1','panel2','cam8'])]:
    # Truth originates here while constructing a controlled bag. Clustering receives only distance/edge matrices.
    for case,ks in [('two',[12,12]),('three',[12,12,12]),('rare',[12,12,3]),('four',[12]*4)]:
        ids=[];tr={}
        for j,l in enumerate(ks):
            seq=sets[bank[j]] if l==12 else [sets[bank[j]][i] for i in (1,6,11)]
            for x in seq:tr[x]=j;ids.append(x)
        ids.sort(key=lambda s:hashlib.sha256(bytes.fromhex(s)).digest());n=len(ids);ar=np.zeros((n,n),bool);vec=np.stack([obs[x][0] for x in ids]);dist=np.clip(1-vec@vec.T,0,2);np.fill_diagonal(dist,0)
        for i,j in itertools.combinations(range(n),2):
            pairkey=tuple(sorted((ids[i],ids[j])));
            if pairkey not in cache:cache[pairkey]=pair(obs[pairkey[0]][1],obs[pairkey[1]][1]);
            ar[i,j]=ar[j,i]=cache[pairkey]
        pred=dict(F=medoids(dist),G=cc(links(ar,False)),T=cc(links(ar,True)));raw.append(dict(tag=tag,case=case,truth=[tr[v] for v in ids],graph=ar.astype(int).tolist(),pred=pred))
    print('sealed',tag,flush=True)
 h=wr('private-evidence.json',raw);wr('private-seal.json',dict(hash=h,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['PROTOCOL_ko.md','observe.py','cluster.py']}));print('all frozen')
if __name__=='__main__':main()

