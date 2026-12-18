from pathlib import Path
import sys,json,hashlib,numpy as np
P=Path(__file__).resolve().parent;O=P.parent/'reports/blind-handoff';sys.path.insert(0,str(P.parent/'dwell_bounds'))
from db_io import data,TEST,AM
from corpus import DEV
from handoff import events,metrics
from dx_stats import calc
def main():
    med=[float(np.nanmedian(data(n)[0][::5,:,0])) for n in DEV];mid=float(np.median(med));res={};nt=0
    for n in TEST:
        raw,_=data(n);raw=raw[::5];nt+=raw.shape[1]
        for width in (4,12):
            xs,ys,gt=events(raw,mid,width)
            for name,dt,dy in [('clean',0,0),('shift',10,2)]:
                key=f'{width}-{name}';z={a:metrics(xs,ys,gt,width,a,dt,dy) for a in 'TDVU'};res.setdefault(key,dict(am=[],pm=[]))['am' if n in AM else 'pm'].append(z)
        print('processed',n,flush=True)
    d=dict(data=res,records=nt,dev_clip_count=len(DEV),test_clip_count=len(TEST),code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','study.py','handoff.py','dx_stats.py')});q=calc(d)
    for name,obj in [('measurements',d),('summary',q)]:(O/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,indent=1)+'\n','utf8',newline='\n')
    print(json.dumps({'main':q['totals']['4-clean'],'scores':q['scores'],'criteria':q['criteria']}),flush=True)
if __name__=='__main__':main()

