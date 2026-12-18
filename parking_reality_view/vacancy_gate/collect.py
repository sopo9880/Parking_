from pathlib import Path
import sys,os,json
from collections import defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'auto_bay_occupancy'),str(ROOT/'bay_heatmap'),str(ROOT/'density_head')]
from observe import groups as lastg,STORE as AOC
from predict import STORE as BLH,EV,HASH,INIT,old_boxes
from shared import split,group,LAB,SRC,RAW,fixed,fetch,sha,put,canonical,data_for
from math_bay import R,C,grid,peaks,heat,norm
from state_math import bilinear,pred
from witness import *
import bridge as ex
import cv2,torch
from torchvision.models import resnet18
from torch.nn import functional as F
STORE=Path(os.environ.get('VGT01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingVacancyGate20261218'));OUT=ROOT/'reports/vacancy-gate'
def source():
    rows,br,old=split();_,_,recent=lastg();pool=defaultdict(list)
    for i,r in enumerate(rows):
        g=group(r)
        if g in EV:pool[g].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(br):pool[r['source']].append((r['pixel'],i,str(r['key']),1))
    def day(r):
        return '-'.join(f'{int(x):02d}' for x in br[r[1]]['date']) if r[3] else r[2].split('/')[1]
    a={}
    for g in EV:
        skip={r[0] for r in old[g][:32]+recent[g]};assert len(skip)==56
        rec=sorted((day(r),r) for r in pool[g] if r[0] not in skip);days=sorted(set(k for k,v in rec));a[g]=[]
        for section in np.array_split(days,3):
            valid=set(section);ls=[(k,v) for k,v in rec if k in valid];n=min(16,len(ls))
            a[g].append([ls[(2*i+1)*len(ls)//(2*n)] for i in range(n)])
        al=sum(a[g],[]);assert len(set(r[0] for _,r in al))==len(al) and max(k for k,_ in a[g][0])<min(k for k,_ in a[g][1])<=max(k for k,_ in a[g][1])<min(k for k,_ in a[g][2])
    return rows,br,a
def packet(g):return STORE/(g+'.json')
def digest():return sha(b''.join(packet(g).read_bytes() for g in EV))
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False
    rows,br,gp=source();fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb');handles=[r for g in ex.SETS for r in ex.picture_list(g)]
    def rgb(r):
        px,i,k,b=r
        if b:
            ck,q,img=ex.read(handles[i]);assert (ck,q)==(br[i]['sha'],px)
        else:
            img,=fetch(fh,rows[i]);assert px==rows[i]['pixel']
        return img
    net=resnet18(weights=None);net.load_state_dict(torch.load(fixed(INIT,HASH),map_location='cpu',weights_only=True));net=net.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def feature(im):
        a=cv2.cvtColor(cv2.resize(im,(1024,576),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB);x=(torch.from_numpy(a).cuda().permute(2,0,1)[None].float()/255-mean)/sd
        l=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))));m=net.layer2(l);h=net.layer3(m);return torch.cat([F.interpolate(s,(R,C),mode='bilinear',align_corners=False) for s in (l,m,h)],1)
    def feats(x):return x[0].permute(1,2,0).cpu().numpy()
    fitb=json.loads((BLH/'fit.json').read_bytes());fita=json.loads((AOC/'fit.json').read_bytes())
    for directory,lock in [(BLH,fitb),(AOC,fita)]:assert sha((directory/'parameters.npz').read_bytes())==lock['parameters']
    with np.load(BLH/'parameters.npz') as z:mu,st,b,yi=[z[k] for k in ('mu','st','b','yi')]
    with np.load(AOC/'parameters.npz') as z:afit=[z[k] for k in ('mu','sd','b')]
    def occupy(im,p):
        x=F.avg_pool2d(feature(im),3,1,1,count_include_pad=False);return pred(bilinear(feats(x),p),afit)
    for g,(setup,bank,late) in gp.items():
        assert min(len(setup),len(bank),len(late))>=8
        d=[];allcent=[];shape=None
        for day,r in setup:
            im=rgb(r);assert shape is None or shape==im.shape[:2];shape=im.shape[:2];z=feats(feature(im));d.append(z@(b/st)+(yi-mu@(b/st)))
            bx=grid(old_boxes(r).reshape(-1,2),shape).reshape(-1,4);allcent.extend((bx[:,:2]+bx[:,2:])/2)
        p=peaks((norm(np.mean(d,axis=0))+norm(heat(allcent)))/2,*fitb['choice']['MH']);pos=[set() for _ in p];neg=[set() for _ in p];audit=[]
        for day,r in bank:
            im=rgb(r);assert im.shape[:2]==shape;m=occupy(im,p);bx=grid(old_boxes(r).reshape(-1,2),shape).reshape(-1,4);aa=assoc(p,bx)
            for i,_ in aa:
                if m[i]>=.5:pos[i].add(day)
            for i in np.flatnonzero(m<.2):neg[i].add(day)
            audit.append(dict(day=day,pixel=r[0],m=m.tolist(),aa=aa))
        predout=[]
        for day,r in late:
            im=rgb(r);assert im.shape[:2]==shape;m=occupy(im,p);a=gates(m,pos,neg)
            predout.append(dict(pixel=r[0],m=m.tolist(),marks={k:np.flatnonzero(v).tolist() for k,v in a.items()}))
        put(packet(g),canonical(dict(shape=shape,p=p.tolist(),stages=[[r[0] for _,r in ss] for ss in (setup,bank,late)],bank=audit,late=predout)))
        print('frozen',g,len(p),[len(ss) for ss in (setup,bank,late)],flush=True)
    fh.close();put(STORE/'seal.json',canonical(dict(predictions=digest(),blh=fitb['parameters'],aoc=fita['parameters'],code={f:sha((HERE/f).read_bytes()) for f in ('PROTOCOL_ko.md','collect.py','witness.py')})))
if __name__=='__main__':main()

