from hs_io import *
from hs_stats import calc
from grade import data_for,valid,boxes_xyxy,in_cells,bb,match,maxcount,overlap
def main():
 rows,br,z,dh,tr,te=cases();s=read(STORE/'seal.json');d=dict(by={},missing={},agree={},options=0)
 for g,ns in te.items():
    rs=[dh[g][i] for i in ns];label=data_for(g,rs,'cars')[0];missing=0;agree=0;ms={k:dict(n=0,truth=0,base=0,hits=0,add=0,tp=0,err=0) for k in 'HBYDPXO'}
    for i,r in zip(ns,rs):
        path=dest(g,i);assert sha(path.read_bytes())==s['checks'][g][str(i)];re=read(path);sh=read(pp(g,i))['shape'];rt=re['routes'];agree+=int(rt['P']==rt['X'])
        if r[2] not in label:missing+=1;continue
        zone,items=label[r[2]];v=valid(sh,zone)
        if not v.any():missing+=1;continue
        filt=lambda a:in_cells(boxes(a),sh,v);gt=filt(boxes_xyxy(items));h=filt(getH(r));io=bb(h,gt);hi=match(io,.5);assert len(hi)==maxcount(io);rem=gt[[u for u in range(len(gt)) if u not in set(hi.values())]].reshape(-1,4);tp=[];num=[]
        for a in re['pred']:
            b=filt(a['boxes']);io=bb(b,rem);assert np.allclose(io,overlap(b,rem));cs=len(match(io,.5));assert cs==maxcount(io);tp.append(cs);num.append(len(b));d['options']+=1
        rt=dict(rt,O=oracle(tp));assert tp[rt['O']]==max(tp)
        for k in ms:
            count,correct=(0,0) if k=='H' else (num[rt[k]],tp[rt[k]]);x=ms[k];x['n']+=1;x['truth']+=len(gt);x['base']+=len(h);x['hits']+=len(hi);x['add']+=count;x['tp']+=correct;x['err']+=abs(len(h)+count-len(gt))
    d['by'][g]=ms;d['missing'][g]=missing;d['agree'][g]=[agree,len(ns)]
 r=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(r));put(OUT/'method-seal.json',canonical({k:v for k,v in s.items() if k!='checks'}));print('done',d['options'],d['missing'],r['criteria'])
if __name__=='__main__':main()

