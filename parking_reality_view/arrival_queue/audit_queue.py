from pathlib import Path
import hashlib,sys,os,zipfile,json
from io import BytesIO
from collections import Counter
import numpy as np
from scheduler import releases,usable
from qstats import evaluate,OUT,percentile
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path[:0]=[str(ROOT/'stale_grid_hold'),str(ROOT/'frame_freshness')]
from policy import grid
from records import read,put,sha,ARCHIVE
STORE=Path(os.environ.get('AMQ01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingArrivalQueue20261218'));GH='3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d'
def audit_policy(tr):
    es=releases(tr['rate']);i=0;fifo=[];p={};last=[-1]*3;rr=0;drop=0;k=tr['method'];earlier=-1.
    def append(c,v):
        nonlocal drop
        if k=='F':fifo.append((c,v));return
        if k in 'QA' and (v<=last[c] or c in p and p[c]>=v):drop+=1;return
        drop+=int(c in p);p[c]=v
    for e in tr['trace']:
        assert earlier<=e['cut']<e['end'];earlier=e['end']
        while i<len(es) and es[i][0]<=e['cut']:
            append(*es[i][1:]);i+=1
        if k=='F':picked=fifo.pop(0)
        else:
            rot=[(rr+j)%3 for j in range(3) if (rr+j)%3 in p]
            c=next(j for j in rot if last[j]==min(last[x] for x in rot)) if k=='A' else rot[0]
            picked=c,p.pop(c);rr=(c+1)%3
        assert picked==(e['c'],e['i']);c,v=picked;last[c]=max(last[c],v)
    for _,c,v in es[i:]:append(c,v)
    assert not p and not fifo and drop==tr['drop'] and drop+len(tr['trace'])==120
def pull_labels():
    gt=ARCHIVE.parent/'multiclass_ground_truth.zip'
    with gt.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==GH
    out={}
    with zipfile.ZipFile(gt) as zz:
        names=set(zz.namelist())
        for sc,(c0,y0) in enumerate([(0,65),(3,153)]):
            for i in range(40):
                a=[]
                for c in range(3):
                    fn=f'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame{y0+i}_cam{c0+c}.txt'
                    if fn not in names:break
                    b=zz.read(fn).strip();bb=np.loadtxt(BytesIO(b),ndmin=2) if b else np.empty((0,4));a.append(grid(bb,(288,360)))
                if len(a)==3:out[sc,i]=np.stack(a)
    return out
def main():
    s=read(STORE/'seal.json');assert s['code']=={n:sha((HERE/n).read_bytes()) for n in s['code']};gh=pull_labels();hashes={};bad=0;dg=hashlib.sha256();checks=audits=0
    def slot():return dict(counts=Counter(),latency=[],processed_per_camera=[0]*6)
    rates={str(h):{k:slot() for k in 'FNQA'} for h in (5,35)}
    for sc in range(2):
        for h in (5,35):
            for r in range(2):
                trial={}
                for k in 'FNQA':
                    dst=STORE/'trials'/f'{sc}-{h}-{r}-{k}.json';dg.update(hashlib.sha256(dst.read_bytes()).digest());z=read(dst);assert (z['sc'],z['rate'],z['repeat'],z['method'])==(sc,h,r,k);audit_policy(z)
                    tr=z['trace'];slotz=rates[str(h)][k];cnt=slotz['counts'];cnt.update(offered=120,done=len(tr),dropped=z['drop'],asked=36);audits+=len(tr)
                    for e in tr:
                        c,i=e['c'],e['i'];key=sc,c,i;bad+=int(e['sha']!=hashes.setdefault(key,e['sha']));slotz['latency'].append(1000*(e['end']-i/h));slotz['processed_per_camera'][sc*3+c]+=1
                    result={};idx=0;latest=[None]*3
                    for i in range(4,40):
                        t=(i+1)/h
                        while idx<len(tr) and tr[idx]['end']<t:
                            e=tr[idx];c=e['c']
                            if latest[c] is None or e['i']>latest[c]['i']:latest[c]=e
                            idx+=1
                        ss=[e['i'] if e is not None else -1 for e in latest];ok=usable(i,ss)
                        independent=[max((e['i'] for e in tr if e['end']<t and e['c']==c),default=-1) for c in range(3)]
                        assert independent==ss and ok==(min(ss)>=0 and all(0<=i-u<=2 for u in ss) and all(abs(a-b)<=1 for a in ss for b in ss));checks+=1
                        cnt['yes']+=int(ok)
                        if ok and (sc,i) in gh:
                            x=np.stack([e['g'] for e in latest]);result[i]=int(np.abs(x-gh[sc,i]).sum());cnt['cell_abs']+=result[i];cnt['cell_n']+=432;cnt['scored_polls']+=1
                    trial[k]=result
                common=set.intersection(*(set(a) for a in trial.values()))
                for k,a in trial.items():
                    c=rates[str(h)][k]['counts'];c['common_abs']+=sum(a[i] for i in common);c['common_n']+=len(common)*432;c['common_polls']+=len(common)
    assert dg.hexdigest()==s['trials'];nq=0
    for m in rates.values():
        for a in m.values():
            a['latency'].sort();assert abs(percentile(a['latency'],.95)-np.percentile(a['latency'],95))<1e-7;nq+=1
    d=dict(rates=rates,unique_inputs=len(hashes),different_digests=bad,policy_decisions=audits,report_checks=checks,quantile_checks=nq,fully_labelled_triplets=len(gh))
    ev=evaluate(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',ev);put(OUT/'seal.json',dict(**s,annotation=GH))
    print(json.dumps(ev),flush=True);print('audits',audits,checks,nq,'labels',len(gh),'sources',len(hashes),'bad',bad);print('counts',[(h,k,a['counts']['yes'],a['counts']['done'],a['counts']['common_polls']) for h,ms in rates.items() for k,a in ms.items()],flush=True)
if __name__=='__main__':main()
