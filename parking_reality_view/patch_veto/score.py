"""Post-seal scoring. Only aggregate results are written to the repository."""
from utils import *
from core import match,matrix
from zipfile import ZipFile
from collections import Counter
import numpy as np,csv
ARMS=('B','D','H','M','P')
def refs():
    truth=read(checked(STORE/'field-counts-private.json','1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1'))['truth']
    gt={}
    with ZipFile(checked(HOME/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip','3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d')) as z:
        prefix='bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
        for n in z.namelist():
            if not n.startswith(prefix) or not n.endswith('.txt'):continue
            k,c=n[len(prefix):-4].split('_cam');key=f'{int(c)}/{int(k)}'
            assert key not in gt
            flat=z.read(n).split();gt[key]=np.array(flat,dtype=float).reshape(-1,4).tolist()
    return np.array(truth,int),gt
def stats(s,g):
    ds,dg=np.diff(s,axis=0),np.diff(g,axis=0)
    return {k:int(v) for k,v in dict(n=g.size,abs_error=abs(s-g).sum(),equal=(s==g).sum(),below=(s<g).sum(),above=(s>g).sum(),changed=(dg!=0).sum(),stable=(dg==0).sum(),delta_hit=((dg!=0)&(ds==dg)).sum(),direction_hit=((dg*ds)>0).sum(),false_change=((dg==0)&(ds!=0)).sum()).items()}
def triples(s,g):
    both=(s==g).all(1);tot=s.sum(1)==g.sum(1);ds,dg=np.diff(s,axis=0),np.diff(g,axis=0)
    st=(dg==0).all(1)
    return {k:int(v) for k,v in dict(n=len(g),joint=both.sum(),sum_equal=tot.sum(),cancellation=(tot&~both).sum(),trans=len(st),stable=st.sum(),changed=(~st).sum(),change_hit=((~st)&(ds==dg).all(1)).sum(),false_change=(st&(ds!=0).any(1)).sum()).items()}
def make():
    pred=getpred();y,gt=refs()
    rs=sorted(pred['site'],key=lambda r:(r['t'],r['group']))
    assert [(r['t'],r['group']) for r in rs]==[(20*t,j) for t in range(124) for j in range(3)] and y.shape==(124,3)
    x={a:np.array([len(r[a]) for r in rs]).reshape(y.shape) for a in ARMS}
    site={};dx={a:np.diff(v,axis=0) for a,v in x.items()};dy=np.diff(y,axis=0)
    for window,t in [('full',0),('late',30)]:
        site[window]={a:dict(total=stats(s[t:],y[t:]),panels=[stats(s[t:,j],y[t:,j]) for j in range(3)],triple=triples(s[t:],y[t:])) for a,s in x.items()}
    cross={}
    for a,d in dx.items():
        good=(dy!=0)&(dx['D']==dy);p=(d==dy)
        focus=(dy[30:,1:]==0);e0=dx['D'][30:,1:]!=0;e1=d[30:,1:]!=0
        cross[a]=dict(saved=int((focus&e0&~e1).sum()),introduced=int((focus&~e0&e1).sum()),lost_true_D=int((good&~p).sum()),new_true=int(((dy!=0)&~good&p).sum()))
    cases=Counter();geometry=Counter();directions=Counter()
    for i in range(31,124):
        for j in (1,2):
            old,r=rs[(i-1)*3+j],rs[i*3+j];d=dx['D'][i-1,j]
            if dy[i-1,j] or not d:continue
            s=np.sign(d);tag='new' if d>0 else 'old'
            cats=[v for k,v,m in r['tag'] if k==tag];assert cats
            f=np.sign(r['F']-old['F'])*s;f='same' if f==1 else 'opposite' if f==-1 else 'flat'
            typ='invalid' if 'invalid' in cats else 'none_changed' if 'changed' not in cats else 'all_changed' if 'static' not in cats else 'some_changed'
            cases[f'{j}:{f}:{typ}']+=1
            toward=matrix(old['D'],r['D'])>=.2
            # Count only imbalance-bearing connected components, not arbitrary overlapping boxes.
            rows,cols=np.where(toward);n=len(old['D']);N=n+len(r['D']);adj=[set() for _ in range(N)]
            for l,h in zip(rows,cols):adj[l].add(n+h);adj[n+h].add(l)
            seen=set();kinds=set()
            for v in range(N):
                if v in seen:continue
                q=[v];node=set()
                while q:
                    h=q.pop()
                    if h in node:continue
                    node.add(h);q.extend(adj[h]-node)
                seen.update(node);a=sum(u<n for u in node);b=len(node)-a
                if a!=b:kinds.add('isolated' if min(a,b)==0 else 'split' if a==1 else 'merge' if b==1 else 'many')
            kind=next(iter(kinds)) if len(kinds)==1 else 'mixed'
            geometry[f'{j}:{kind}:{typ}']+=1
            directions[f'{j}:{typ}:'+('removed' if dx['P'][i-1,j]==0 else 'remains')]+=1
    pub={}
    for name,rows in [('all',pred['epfl']),('annotation_only',[r for r in pred['epfl'] if r['key'] in gt])]:
        pub[name]={}
        for a in ARMS:
            z=Counter()
            for r in rows:
                b=r[a];g=gt.get(r['key'],[]);m=len(match(b,g,.5));n=len(g);k=len(b)
                z.update(dict(n=1,truth=n,pred=k,tp=m,fp=k-m,fn=n-m,equal=int(k==n),joint=int(k==m==n),abs_error=abs(n-k)))
            pub[name][a]=dict(z)
    sd=site['full']['D']['total'];assert (sd['abs_error'],sd['false_change'],sd['delta_hit'])==(226,122,15)
    assert sum(cases.values())==84 and sum(geometry.values())==84
    lower=lambda a:sum(u['false_change'] for u in site['late'][a]['panels'][1:])
    return dict(id='PVT01',seal=sha(LAB/'predictions.json'),site=site,cross=cross,focus=dict(panel_rf_patch=dict(sorted(cases.items())),panel_geometry_patch=dict(sorted(geometry.items())),panel_patch_outcome=dict(sorted(directions.items()))),public=pub,criteria=[lower('P')<=lower('D')-10 and lower('P')<lower('M'),site['full']['P']['total']['delta_hit']>=15 and cross['P']['lost_true_D']==0,site['late']['P']['triple']['joint']>=5,pub['all']['P']['joint']>=26 and pub['all']['P']['fp']<=pub['all']['D']['fp']])
if __name__=='__main__':
    z=make();put(OUT/'aggregate.json',z)
    with (OUT/'summary.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['window','arm','n','abs_error','exact','true_delta','false_change','all_panels','cancelled'])
        for scope,arms in z['site'].items():
            for a,v in arms.items():
                t=v['total'];h=v['triple']
                w.writerow([scope,a,t['n'],t['abs_error'],t['equal'],t['delta_hit'],t['false_change'],h['joint'],h['cancellation']])
    print('criteria',z['criteria']);print('cross',z['cross']);print('EPFL',z['public']['all']);print('focus',z['focus']);print((OUT/'summary.csv').read_text());print('late panels',[(a,[(v['false_change'],v['delta_hit']) for v in b['panels']]) for a,b in z['site']['late'].items()])
