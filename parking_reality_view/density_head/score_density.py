"""Load evaluation annotations only after image-only predictions are sealed. Independent histogram and scalar-loop audit."""
from shared import *
from density_math import R,C,valid,values,hist
from result_math import summary
from collections import Counter
import numpy as np,math
def read(p):return json.loads(p.read_bytes())
def main():
    rows,br,gs=split();lock=read(STORE/'seal.json');assert lock['predictions']==seal(gs) and lock['train']==sha((STORE/'train.json').read_bytes())
    assert lock['code']=={f:sha((HERE/f).read_bytes()) for f in lock['code']};training=read(STORE/'train.json');cams={};audit=Counter();hd={}
    for g in EVAL:
        rs=gs[g];labels,digest=data_for(g,rs,'cars');hd[g]=digest;cnt=Counter();methods={k:Counter() for k in 'HPAM'}
        for j,r in enumerate(rs):
            cnt['selected']+=1
            if r[2] not in labels:cnt['missing_label']+=1;continue
            z=read(pp(g,j));shape=z['shape'];zone,items=labels[r[2]]
            roi=valid(shape,zone);validix=list(zip(*np.nonzero(roi)))
            if not validix:cnt['no_full_cell']+=1;continue
            h,w=shape
            alt=[]
            for yy in range(R):
                for xx in range(C):
                    corners=[(u*w/C,v*h/R) for u in (xx,xx+1) for v in (yy,yy+1)]
                    if zone is None or all(zone[0]<=a<=zone[0]+zone[2] and zone[1]<=b<=zone[1]+zone[3] for a,b in corners):alt.append((yy,xx))
            assert validix==alt;audit['roi_cells']+=R*C
            raw=read((LAB/'bridge/records'/f'{r[1]:04d}.json') if r[3] else (LAB/'public'/f'{r[1]:04d}-0.json'));assert raw['index']==r[1] and raw['pixel']==r[0]
            hb=raw['result']['boxes'] if r[3] else raw['out']['boxes']['H']
            target,xy=values(boxes_xyxy(items),shape);H,hy=values(hb,shape)
            assert np.array_equal(hist(xy,shape),target) and np.array_equal(hist(hy,shape),H);audit['histograms']+=2
            gt=target[roi];y=gt==0;cnt.update(dict(frames=1,full_cells=len(gt),vehicles=int(gt.sum()),empty=int(y.sum()),occupied=int((~y).sum()),H=int(H[roi].sum())))
            v={'H':H,**z['out']}
            for k in 'HPAM':
                p=np.asarray(v[k],float);pred=p[roi];assert np.isfinite(pred).all() and pred.min()>=0
                err=pred-gt;absval=np.abs(err);a=dict(cell=float(absval.mean()),frame=abs(float(err.sum())),bias=float(err.sum()))
                if y.any():a['empty']=float(pred[y].mean())
                if (~y).any():a['occupied']=float(absval[~y].mean())
                di=[float(p[u,q]-target[u,q]) for u,q in alt];assert abs(math.fsum(map(abs,di))/len(di)-a['cell'])<1e-8 and abs(abs(math.fsum(di))-a['frame'])<1e-8
                if y.any():assert abs(math.fsum(e for e,(u,q) in zip(di,alt) if target[u,q]==0)/int(y.sum())-a['empty'])<1e-8
                if (~y).any():assert abs(math.fsum(abs(e) for e,(u,q) in zip(di,alt) if target[u,q]>0)/int((~y).sum())-a['occupied'])<1e-8
                audit['method_frames']+=1
                for n,val in a.items():methods[k]['sum_'+n]+=val;methods[k]['n_'+n]+=1
        assert cnt['selected']==cnt['frames']+cnt['missing_label']+cnt['no_full_cell'];cams[g]=dict(counts=cnt,methods=methods)
    d=dict(cameras=cams,audit=audit,train=training['ledger']);v=summary(d)
    put(OUT/'counts.json',canonical(d));put(OUT/'summary.json',canonical(v));put(OUT/'seal.json',canonical(dict(**lock,initial=training['initial'],parameters=training['parameters'],eval_annotations=hd,gpu=training['gpu'],torch=training['torch'])))
    print(json.dumps(v),flush=True);print('counts',[(g,v['counts']) for g,v in cams.items()],audit,flush=True)
if __name__=='__main__':main()
