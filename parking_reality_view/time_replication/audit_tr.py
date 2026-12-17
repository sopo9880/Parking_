"""Alternate evaluator: dense all-pairs distance blocks, tick maps and scalar arithmetic.

No call to phase.py, predict_tr.py, score_tr.py, summary_tr.py or witness.py.
"""
from collections import Counter
import math
import numpy as np
from scipy.spatial.distance import cdist
from config_tr import (OUT, pins, private, get, need, read, store, save_distinct, SPLIT, run_cli)
from predict import hash_rows
from audit_dw import error


def match_rows(P,a,b):
    if not len(P) or not len(a) or not len(b):
        return
    def project(x):
        y=P@np.vstack([x.T,np.ones(len(x))])
        return (y[:2]/y[2]).T
    left=project(a[:,1:3])
    first=project(a[:,1:3]+a[:,3:5])-left
    for begin in range(0,len(a),128):
        distance=cdist(left[begin:begin+128],b[:,1:3])
        ii,jj=np.nonzero(distance<=1.15)
        for iz,jz in zip(ii,jj):
            i=int(iz)+begin
            j=int(jz)
            dx,dy=first[i]
            ex,ey=b[j,3:5]
            if dx*ex+dy*ey>=.85*max(1e-8,math.hypot(dx,dy))*max(1e-8,math.hypot(ex,ey)):
                yield int(a[i,0]),int(b[j,0]),float(distance[iz,jz]),int(a[i,-1]),int(b[j,-1])


def tables(P,a,b,late=False):
    rows={q:{} for q in range(-10,11)}
    controls={q:{} for q in range(-193,195)} if late else None
    for t,u,d,i,j in match_rows(P,a,b):
        delta=u-t
        if -10<=delta<=10:
            line=rows[delta]
            if t not in line or line[t][0]>d:
                line[t]=(d,i,j)
        if late and 16<=t<=371:
            q=(delta+193)%388-193
            val=math.floor(1000*math.exp(-.5*(d/.45)**2)+.5)
            controls[q][t]=max(controls[q].get(t,0),val)
    return rows,controls


def score(early,late=None):
    # Tag late track numbers to keep them separate from the first window.
    lines={k:dict(z) for k,z in early.items()}
    if late is not None:
        for q,rows in late.items():
            for t,(d,i,j) in rows.items():
                lines[q][t+470]=(d,-1-i,-1-j)
    mass={q:sum(math.exp(-.5*(e[0]/.45)**2) for _,e in sorted(v.items())) for q,v in lines.items()}
    if not any(mass.values()):
        return [0]*7
    lag=max(mass,key=mass.get)
    value=mass[lag]
    rival=max(v for q,v in mass.items() if abs(q-lag)>=2)
    kept={t:(i,j) for t,(d,i,j) in lines[lag].items() if d<=.85}
    span=max(kept)-min(kept) if kept else 0
    passed=len(kept)>=10 and span>=12 and value>=12 and value>1.4*rival
    return [lag,len(kept),span,round(value*1000),round(rival*1000),len(set(kept.values())),int(passed)]


def challenge(rows,lag):
    values={}
    for q,entry in rows.items():
        sums=Counter()
        for tick,value in entry.items():
            sums[(tick-16)//25]+=value
        values[q]=sum((v*6000)//(v+6000) for v in sums.values())
    choice=max([lag,lag-1,lag+1],key=values.get)
    ticks=[t for t,v in rows[choice].items() if v>=168]
    n=len(ticks)
    span=max(ticks)-min(ticks) if ticks else 0
    w=values[choice]
    rival=max(v for q,v in values.items() if abs(q)<=16 and abs(q-lag)>1)
    rem=sum(v>=w for q,v in values.items() if abs(q)>16)
    valid=n>=8 and span>=10 and w>=4000 and rival<w and rem<8
    return [choice,n,span,w,rival,rem,int(valid)]


def audit_one(d,rows,summary):
    g=[error(d,0,1,0),error(d,1,2,1),error(d,0,2,2)]
    summary['grid_points']+=sum(z for x,y,z in g)
    cache={}
    checked={}
    for n in range(13):
        if n<=2:
            pair=n
        else:
            pair=(n+1)%2
        i,j=[(0,1),(1,2),(0,2)][pair]
        swap=n in (3,4)
        jump=(0 if n<5 else [-6,6,-3,3][(n-5)//2])
        ref=int(d[f'O{i}'][0])-int(d[f'O{j}'][0])
        before=ref-470*int(swap)
        after=ref+470*int(swap)+jump
        geo=int(0<=g[pair][1]<=1.25)
        row=rows[str(n)]
        need([g[pair][0],geo,before,after]==[row[k] for k in ['mm','geo','ref','later']],'truth')
        P=d[f'P{pair}']
        if (pair,swap) not in cache:
            cache[pair,swap]=tables(P,d[f'T{i}_0'],d[f'T{j}_{int(swap)}'])[0]
        early=cache[pair,swap]
        late,phases=tables(P,d[f'T{i}_10'],d[f'T{j}_{2 if swap else 10+jump}'],True)
        w,p,h=score(early),score(early,late),score(late)
        r=challenge(phases,w[0])
        need([w,p,h,r]==[row[k] for k in ['first','pool','second','confirm']],('phase',n))
        decisions=[w[6],p[6],int(w[6] and h[6] and abs(w[0]-h[0])<2),w[6]*r[6]]
        need(decisions==row['take']==d[f'A{n}'].tolist(),'decision')
        kind='near' if n<=1 else 'apart' if n==2 else 'swap' if n<=4 else 'jump' if n<=8 else 'small'
        summary['cases']+=1
        summary['phase_cells']+=len(phases)
        summary['lag_cells']+=63
        for m,q,take in zip('WPHR',[w[0],p[0],w[0],w[0]],decisions):
            # No direct access to the experimental group in the truth predicate.
            good=int(take and geo and abs(q-before)<=1 and abs(q-after)<=1)
            z=checked.setdefault((m,kind),Counter())
            z.update(n=1,good=good,approved=take,bad=take-good,held=1-take)
            summary['decisions']+=1
    return checked


def run(stage):
    seal,counts,result=[read(store()/(stage+'-'+label+'.json')) for label in ['seal','counts','results']]
    if stage!='dev' or (OUT/(stage+'-seal.json')).exists():
        need(seal==get(stage+'-seal'),'seal')
    need(seal['code']==pins(),'pins')
    checked=Counter()
    totals={}
    for sn in SPLIT[stage]:
        one={}
        for k in range(2):
            with np.load(private(sn,k),allow_pickle=False) as a:
                data=dict(a)
            need(hash_rows(data)==seal['scenes'][str(sn)]['rigs'][str(k)]['bundle'],'fingerprint')
            for key,v in audit_one(data,counts[str(sn)][str(k)],checked).items():
                one.setdefault(key,Counter()).update(v)
                totals.setdefault(key,Counter()).update(v)
        for (m,group),values in one.items():
            need(result['per_scene'][str(sn)][m][group]==dict(values),'scene totals')
            checked['totals']+=len(values)
        print('independent',stage,sn,flush=True)
    for (m,group),values in totals.items():
        need(result['method'][m][group]==dict(values),'method totals')
        checked['totals']+=len(values)
    report=dict(checked,errors=0)
    save_distinct(store()/(stage+'-audit.json'),report)
    print(stage,report,flush=True)


if __name__=='__main__':
    run_cli(run)
