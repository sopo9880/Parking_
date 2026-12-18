import itertools
from collections import Counter
import numpy as np
def normal(v):
 x=np.asarray(v,float);s=np.linalg.norm(x);return x/max(1e-12,s)
def dist(v):
 x=np.stack([normal(z) for z in v]);a=(1-x@x.T).clip(0,2);np.fill_diagonal(a,0);return a
def threshold(mat,orig):
 d=[float(mat[i,j]) for i,j in itertools.combinations(range(len(orig)),2)if orig[i]!=orig[j]]
 if not d:raise ValueError('calibration needs two domains')
 return .9*min(d)
def groups(mat,t,complete=False):
 n=len(mat);b=[(i,)for i in range(n)]
 while True:
    choice=None
    for i,j in itertools.combinations(range(len(b)),2):
       v=mat[np.ix_(b[i],b[j])];d=float(v.max()if complete else v.min());key=(d,b[i],b[j],i,j)
       if d<=t and(choice is None or key<choice):choice=key
    if choice is None:break
    *_,i,j=choice;v=tuple(sorted(b[i]+b[j]));b=[x for k,x in enumerate(b)if k not in (i,j)]+[v];b.sort()
 y=[-1]*n
 for l,v in enumerate(b):
    if len(v)>=3:
       for i in v:y[i]=l
 return y
def metrics(y,tr):
 g=set(k for k in y if k>=0);cnt=Counter(n=len(y),assigned=sum(k>=0 for k in y),clusters=len(g),expected=len(set(tr)),mixed=sum(len({t for k,t in zip(y,tr)if k==a})>1 for a in g));cnt.update(truth=0,tp=0,fp=0,rare_truth=0,rare_tp=0)
 for i,j in itertools.combinations(range(len(y)),2):
    t=tr[i]==tr[j];m=y[i]>=0 and y[i]==y[j];rare=t and tr.count(tr[i])==3
    cnt['truth']+=int(t);cnt['tp']+=int(t and m);cnt['fp']+=int(not t and m);cnt['rare_truth']+=int(rare);cnt['rare_tp']+=int(rare and m)
 cnt['exact']=int(cnt['tp']==cnt['truth']and not cnt['fp'] and cnt['assigned']==cnt['n']);return dict(cnt)
def summary(cases):
 by={};arms='LO NPH'.replace(' ','')
 for tag in ('all','public_bal','field_bal','rare'):
    bs=[z for z in cases if tag=='all'or(tag=='public_bal'and z['set']!='field'and z['case']=='three')or(tag=='field_bal'and z['set']=='field'and z['case']=='three')or(tag=='rare'and z['case']=='rare')];by[tag]={}
    for a in arms:
       c=Counter()
       for v in bs:c.update(v['metrics'][a])
       by[tag][a]=dict(c)
 a=by['all']['H'];p=by['public_bal']['H'];f=by['field_bal']['H'];r=by['rare']['H'];o=by['public_bal']['O'];g=by['all']['P'];flags=[a['fp']==0,p['tp']>=.8*p['truth'],f['tp']>=.9*f['truth'],p['tp']>=o['tp']+.2*p['truth'],r['rare_tp']>=6 and r['fp']==0,a['fp']<=g['fp']and a['tp']>=.9*g['tp']]
 return dict(groups=by,criteria=flags)

