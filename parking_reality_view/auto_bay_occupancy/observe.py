from pathlib import Path
import os,sys,json
from collections import defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'bay_heatmap'),str(ROOT/'density_head')]
from predict import hdr,seal,EV,TR,DEV,INIT,HASH,old_boxes,STORE as SOURCE
from shared import split,group,LAB,SRC,fixed,RAW,fetch,sha,put,canonical,data_for
from math_bay import label,grid,R,C
from state_math import *
import bridge as ex
import cv2,torch
from torch.nn import functional as F
from torchvision.models import resnet18
STORE=Path(os.environ.get('AOC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingAutoBayOccupancy20261218'));OUT=ROOT/'reports/auto-bay-occupancy'
def groups():
    rows,br,gs=split();pool=defaultdict(list)
    for i,r in enumerate(rows):
        g=group(r)
        if g in EV:pool[g].append((r['pixel'],i,str(r['key']),0))
    for i,r in enumerate(br):
        if r['source'] in EV:pool[r['source']].append((r['pixel'],i,str(r['key']),1))
    sg={g:gs[g][:24] for g in TR};sg[DEV]=gs[DEV][:16]
    for g in EV:
        exclude={r[0] for r in gs[g][:32]};sg[g]=sorted(r for r in pool[g] if r[0] not in exclude)[-24:]
    assert sum(len(v) for v in sg.values())==len({r[0] for rs in sg.values() for r in rs})==280
    return rows,br,sg
def pkt(g,j):return STORE/g/(str(j)+'.json')
def digest():return sha(b''.join(pkt(g,j).read_bytes() for g in EV for j in range(24)))
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.manual_seed(0)
    rows,br,gs=groups();assert json.loads((SOURCE/'seal.json').read_bytes())['prediction']==seal()
    fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb');handles=[r for g in ex.SETS for r in ex.picture_list(g)]
    def picture(r):
        pix,i,k,b=r
        if b:
            ck,q,v=ex.read(handles[i]);assert (ck,q)==(br[i]['sha'],pix)
        else:
            v,=fetch(fh,rows[i]);assert pix==rows[i]['pixel']
        return v
    net=resnet18(weights=None);net.load_state_dict(torch.load(fixed(INIT,HASH),map_location='cpu',weights_only=True));net=net.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def feat(im,p):
        a=cv2.cvtColor(cv2.resize(im,(1024,576),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB);z=(torch.from_numpy(a).cuda().permute(2,0,1)[None].float()/255-mean)/sd
        q=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(z)))));v=net.layer2(q);w=net.layer3(v)
        st=torch.cat([F.interpolate(n,(R,C),mode='bilinear',align_corners=False) for n in (q,v,w)],1)
        st=F.avg_pool2d(st,3,1,1,count_include_pad=False)[0].permute(1,2,0).cpu().numpy();return bilinear(st,p)
    xs=[];ys=[];ws=[];ledger={}
    for g in TR:
        rs=gs[g];labs,h=data_for(g,rs,'spots');a=[];b=[];used=0
        for r in rs:
            if r[2] not in labs:continue
            im=picture(r);l=label(labs[r[2]],im.shape[:2]);p=l[:,:2];y=l[:,3].astype(int);assert set(y)<=set((0,1))
            for flip in (False,True):
                xy=p.copy()
                if flip:xy[:,0]=C-1-xy[:,0]
                a.append(feat(im[:,::-1].copy() if flip else im,xy));b.append(y)
            used+=1
        x=np.concatenate(a);y=np.concatenate(b);n=np.bincount(y,minlength=2);assert np.all(n>0);xs.append(x);ys.append(y);ws.append(1/n[y]);ledger[g]=dict(images=used,counts=(n//2).tolist(),archive=h)
    fit=train(np.concatenate(xs),np.concatenate(ys),np.concatenate(ws));del xs
    STORE.mkdir(parents=True,exist_ok=True);fp=STORE/'parameters.npz'
    if not fp.exists():np.savez(fp,**dict(zip(('mu','sd','b'),fit)))
    with np.load(fp) as m:
        for k,v in zip(('mu','sd','b'),fit):assert np.allclose(m[k],v)
    def scores(r,im,p):
        b=old_boxes(r);b=grid(b.reshape(-1,2),im.shape[:2]).reshape(-1,4);h=score_h(p,b);m=pred(feat(im,p),fit)
        return dict(H=h,M=m,F=(h+m)/2)
    records=gs[DEV];labs,h=data_for(DEV,records,'spots');dev={k:[] for k in ('H','M','F','y')};used=0
    for r in records:
        if r[2] not in labs:continue
        im=picture(r);l=label(labs[r[2]],im.shape[:2]);v=scores(r,im,l[:,:2]);dev['y'].extend(l[:,3].astype(int));used+=1
        for k in v:dev[k].extend(v[k])
    y=np.asarray(dev.pop('y'));cut={k:max((devf(y,np.asarray(v)>=t),t) for t in (.2,.35,.5,.65,.8))[1] for k,v in dev.items()}
    put(STORE/'fit.json',canonical(dict(train=ledger,development_images=used,development=DEV,dev_arch=h,cut=cut,parameters=sha(fp.read_bytes()),initial=HASH)))
    for g in EV:
        source=json.loads(hdr(g).read_bytes());p=np.array(source['out']['MH'],float).reshape(-1,2);shape=source['shape']
        for j,r in enumerate(gs[g]):
            im=picture(r);assert list(im.shape[:2])==shape;v=scores(r,im,p);o=classify(v,cut)
            put(pkt(g,j),canonical(dict(pixel=r[0],source=sha(hdr(g).read_bytes()),scores={k:a.tolist() for k,a in v.items()},out={k:a.tolist() for k,a in o.items()})))
        print('sealed',g,len(p),flush=True)
    fh.close();put(STORE/'seal.json',canonical(dict(inference=digest(),base=seal(),fit=sha((STORE/'fit.json').read_bytes()),code={f:sha((HERE/f).read_bytes()) for f in ('observe.py','state_math.py','PROTOCOL_ko.md')})))
if __name__=='__main__':main()

