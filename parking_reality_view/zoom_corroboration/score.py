from hc_io import *
from hc_stats import calc
from grade import data_for,valid,boxes_xyxy,in_cells,bb,match,maxcount,overlap,boxes
def main():
 rows,br,z,tr,gs=cohort();s=read(STORE/'seal.json');d=dict(by={},missing={},ncheck=0,paired_raw=0,common_raw=0)
 for g,rs in gs.items():
    lab=data_for(g,rs,'cars')[0];ms={k:dict(n=0,truth=0,base=0,hits=0,add=0,tp=0,err=0) for k in 'HAVBQT'};lost=0
    for j,r in enumerate(rs):
        w=path(g,j);assert sha(w.read_bytes())==s['checks'][g][j];a=read(w);p=a['pred'];sh=a['shape'];assert len(p['B'])==len(p['Q']);d['paired_raw']+=len(p['B']);d['common_raw']+=a['common']
        if r[2] not in lab:lost+=1;continue
        zone,things=lab[r[2]];eligible=valid(sh,zone)
        if not eligible.any():lost+=1;continue
        filt=lambda q:in_cells(boxes(q),sh,eligible);h=filt(getH(r));gt=filt(boxes_xyxy(things));pa=bb(h,gt);hm=match(pa,.5);assert len(hm)==maxcount(pa);rem=gt[[i for i in range(len(gt)) if i not in set(hm.values())]].reshape(-1,4)
        for k,rec in ms.items():
            b=filt([] if k=='H' else p[k]);pa=bb(b,rem);assert np.allclose(pa,overlap(b,rem));tp=len(match(pa,.5));assert tp==maxcount(pa);d['ncheck']+=1;rec['n']+=1;rec['truth']+=len(gt);rec['base']+=len(h);rec['hits']+=len(hm);rec['add']+=len(b);rec['tp']+=tp;rec['err']+=abs(len(h)+len(b)-len(gt))
    d['by'][g]=ms;d['missing'][g]=lost
 out=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(out));put(OUT/'method-seal.json',canonical({k:v for k,v in s.items() if k!='checks'}));print('DONE',d['ncheck'],d['missing'],d['common_raw'],d['paired_raw'],out['criteria'])
if __name__=='__main__':main()

