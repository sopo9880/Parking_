from pathlib import Path
import sys,json,hashlib,numpy as np
P=Path(__file__).resolve().parent;O=P.parent/'reports/pass-clock';sys.path[:0]=[str(P.parent/'dwell_bounds'),str(P.parent/'blind_handoff')]
from db_io import data,TEST
from corpus import DEV
from handoff import events,infer
from calibrate import stamp,subset,fit
from pt_stats import calc
def main():
 mid=float(np.median([np.nanmedian(data(n)[0][::5,:,0]) for n in DEV]));res={}
 for n in TEST:
    raw,_=data(n);raw=raw[::5];half=(len(raw)-1)/2
    for w in (4,12):
        xx,yy,truth=events(raw,mid,w);ax,ay,train=subset(xx,yy,truth,lambda t:t<=half-30);bx,by,test=subset(xx,yy,truth,lambda t:t>=half+30)
        for name,sa,sb in [('loss',-10,-10),('zero',0,0),('lead',10,10),('reverse',10,-10)]:
            ix,iy=stamp(ax,ay,sa);h,pairs=fit(ix,iy,w);z={};ex,en=stamp(bx,by,sb)
            for m,v in h.items():
                cx,cy=stamp(ex,en,-(v or 0));oy=sorted(range(len(cy)),key=lambda j:cy[j]);pred,_,_=infer(cx,[cy[j] for j in oy],w,'U');pp={(oy[j],i) for j,i in pred.items()};tp=len(pp&set(test.items()));assert tp==sum(test.get(j)==i for j,i in pp);z[m]=dict(pred=len(pp),tp=tp,truth=len(test))
            r=dict(truth_shift=sa,applied_test_shift=sb,hat=h,pairs=len(pairs),right_pairs=sum(train.get(j)==i for i,j in pairs),m=z);res.setdefault(f'{w}-{name}',[]).append(r)
    print('scored clip',n,flush=True)
 d=dict(data=res,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('study.py','calibrate.py','pt_stats.py','PROTOCOL_ko.md')});q=calc(d)
 for k,v in [('measurements',d),('summary',q)]:(O/(k+'.json')).write_text(json.dumps(v,sort_keys=True,indent=1)+'\n','utf8',newline='\n')
 print(json.dumps(dict(nonzero=q['nonzero'],zero=q['by']['4-zero']['V'],reverse=q['by']['4-reverse'],criteria=q['criteria'])),flush=True)
if __name__=='__main__':main()

