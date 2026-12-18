from zr_io import *
from zr_stats import calc
from grade import get_refs,data_for,valid,boxes_xyxy,in_cells,bb,match,maxcount,overlap
def main():
 rows,br,gr=split();s=read(STORE/'seal.json');assert s['prior']==seal(gr);refs=get_refs(rows);d=dict(by={},checks=0,missing={},unique=0,case_ms={},routing_equal={});oldall=read(ROOT/'reports/zoom-witness-cap/counts.json')['cameras']
 for g,rs in gr.items():
    label=data_for(g,rs,'cars')[0] if g not in ('day','night') else {r[2]:(a['zone'],a['items']) for r in rs for a in [refs.get(('ndis',r[2]))] if a is not None}
    ms={k:dict(n=0,truth=0,hits=0,base=0,add=0,tp=0,err=0) for k in 'HBYDWF'};missing=0;tt={k:[] for k in 'BYDW'};eq=[0,0]
    for j,r in enumerate(rs):
        wp=path(g,j);assert sha(wp.read_bytes())==s['checks'][g][j];pk=read(packet(g,j));z=read(wp);d['unique']+=len(z['records']);eq[0]+=int(z['off']['D']==z['off']['W']);eq[1]+=1
        for k in tt:tt[k].append(z['records'][str(z['off'][k])]['ms'])
        if r[2] not in label:missing+=1;continue
        zone,l=label[r[2]];shape=pk['shape'];v=valid(shape,zone)
        if not v.any():missing+=1;continue
        filt=lambda a:in_cells(boxes(a),shape,v);truth=filt(boxes_xyxy(l));hb=filt(getH(r));pa=bb(hb,truth);hi=match(pa,.5);assert len(hi)==maxcount(pa);rm=truth[[i for i in range(len(truth)) if i not in set(hi.values())]].reshape(-1,4)
        for k in ms:
            add=filt([] if k=='H' else pk['R'] if k=='F' else z['records'][str(z['off'][k])]['boxes']);pa=bb(add,rm);assert np.allclose(pa,overlap(add,rm));tp=len(match(pa,.5));assert tp==maxcount(pa);d['checks']+=1
            row=ms[k];row['n']+=1;row['truth']+=len(truth);row['hits']+=len(hi);row['base']+=len(hb);row['add']+=len(add);row['tp']+=tp;row['err']+=abs(len(hb)+len(add)-len(truth))
    d['by'][g]=ms;d['missing'][g]=missing;d['routing_equal'][g]=eq;d['case_ms'][g]={k:np.percentile(t,[50,95]).tolist() for k,t in tt.items()}
    old=oldall[g]['counts'];f=ms['F'];assert [f['n'],f['truth'],f['hits'],f['add'],f['tp']]==[old['frames'],old['truth'],old['H_tp'],old.get('R_new',0),old.get('R_tp',0)]
 out=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(out));put(OUT/'method-seal.json',canonical({n:q for n,q in s.items() if n!='checks'}));print('done',d['checks'],d['unique'],d['missing'],out['criteria'])
if __name__=='__main__':main()

