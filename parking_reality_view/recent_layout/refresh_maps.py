from pathlib import Path
import sys,json,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'vacancy_gate'))
from collect import source as previous,group,old_boxes,fixed,fetch,SRC,LAB,RAW,BLH,AOC,EV,HASH,INIT,ex,sha,canonical,put,data_for
from observe import groups as aocgroups
from shared import split
from math_bay import R,C,peaks,grid,heat,norm
from state_math import bilinear,pred
from layout_gate import *
import cv2,torch
from torch.nn import functional as F
from torchvision.models import resnet18
STORE=Path(os.environ.get('RLM01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingRecentLayout20261218'));OUT=ROOT/'reports/recent-layout'
def cohort():
    rows,br,old=split();_,_,ar=aocgroups();_,_,prev=previous();pool={g:[] for g in EV}
    for i,r in enumerate(rows):
        g=group(r)
        if g in EV:pool[g].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(br):pool[r['source']].append((r['pixel'],i,str(r['key']),1))
    result={}
    for g in EV:
        ban={r[0] for r in old[g][:32]+ar[g]}|{r[0] for sec in prev[g] for dt,r in sec}
        def day(r):return '-'.join(f'{int(x):02d}' for x in br[r[1]]['date']) if r[3] else r[2].split('/')[1]
        ls=sorted((day(r),r) for r in pool[g] if r[0] not in ban);days=sorted({x for x,r in ls});result[g]=[]
        for part in np.array_split(days,3):
            dates=set(part);v=[(dt,r) for dt,r in ls if dt in dates];n=min(8,len(v));assert n>=4,(g,n)
            result[g].append([v[(2*i+1)*len(v)//(2*n)] for i in range(n)])
        a,m,b=result[g];assert max(k for k,_ in a)<min(k for k,_ in m)<=max(k for k,_ in m)<min(k for k,_ in b)
    ids=[r[0] for sets in result.values() for sec in sets for dt,r in sec];assert len(ids)==len(set(ids));return rows,br,result
def path(g):return STORE/(g+'.json')
def seal():return sha(b''.join(path(g).read_bytes() for g in EV))
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False
    rows,br,gs=cohort();fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb');handles=[r for g in ex.SETS for r in ex.picture_list(g)]
    def im(r):
        pix,i,k,b=r
        if b:ck,q,v=ex.read(handles[i]);assert (ck,q)==(br[i]['sha'],pix)
        else:v,=fetch(fh,rows[i]);assert pix==rows[i]['pixel']
        return v
    net=resnet18(weights=None);net.load_state_dict(torch.load(fixed(INIT,HASH),map_location='cpu',weights_only=True));net=net.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def ft(v):
        a=cv2.cvtColor(cv2.resize(v,(1024,576),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB);x=(torch.from_numpy(a).cuda().permute(2,0,1)[None].float()/255-mean)/std
        a=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))));b=net.layer2(a);c=net.layer3(b)
        return torch.cat([F.interpolate(t,(R,C),mode='bilinear',align_corners=False) for t in (a,b,c)],1)
    def cpu(q):return q[0].permute(1,2,0).cpu().numpy()
    fb=json.loads((BLH/'fit.json').read_bytes());fa=json.loads((AOC/'fit.json').read_bytes())
    for directory,lock in [(BLH,fb),(AOC,fa)]:assert sha((directory/'parameters.npz').read_bytes())==lock['parameters']
    with np.load(BLH/'parameters.npz') as z:mu,st,bb,yi=[z[k] for k in ('mu','st','b','yi')]
    with np.load(AOC/'parameters.npz') as z:of=[z[k] for k in ('mu','sd','b')]
    for g,(early,mid,late) in gs.items():
        shape=None;ds=[];pts=[]
        for date,r in early+mid:
            v=im(r);assert shape is None or shape==v.shape[:2];shape=v.shape[:2];ds.append(cpu(ft(v))@(bb/st)+(yi-mu@(bb/st)));b=grid(old_boxes(r).reshape(-1,2),shape).reshape(-1,4);pts.append((b[:,:2]+b[:,2:])/2)
        def lm(ix):
            h=norm(heat(np.concatenate([pts[i] for i in ix])));m=norm(np.mean([ds[i] for i in ix],axis=0));return peaks((h+m)/2,*fb['choice']['MH'])
        midx=list(range(len(early),len(ds)));p={'O':lm(range(len(early))),'R':lm(midx),'L':lm(midx[::2]),'J':lm(midx[1::2])}
        one=similarity(p['O'],p['R']);two=similarity(p['L'],p['J']);choice=choose(one[0],two[0])
        # Persist decision independently before any late RGB inference.
        lock=dict(shape=shape,choice=choice,comparison=[one,two],maps={k:a.tolist() for k,a in p.items()})
        put(STORE/(g+'-decision.json'),canonical(lock));lo=[]
        for _,r in late:
            v=im(r);assert shape==v.shape[:2];raw=cpu(F.avg_pool2d(ft(v),3,1,1,count_include_pad=False));lo.append(dict(pixel=r[0],empty={k:(pred(bilinear(raw,p[k]),of)<.5).tolist() for k in ('O','R')}))
        put(path(g),canonical(dict(lock,images=[[r[0] for _,r in sec] for sec in (early,mid,late)],late=lo)))
        print('sealed',g,choice,one,two,flush=True)
    fh.close();put(STORE/'seal.json',canonical(dict(predictions=seal(),blh=fb['parameters'],aoc=fa['parameters'],code={x:sha((HERE/x).read_bytes()) for x in ('PROTOCOL_ko.md','refresh_maps.py','layout_gate.py')})))
if __name__=='__main__':main()

