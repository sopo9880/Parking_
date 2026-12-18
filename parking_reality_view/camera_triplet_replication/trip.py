import bisect
def nearest(s,t):
 p=bisect.bisect_left(s,t);v=s[max(0,p-1):p+1]
 if not v or(len(v)==2 and abs(v[0]-t)==abs(v[1]-t)):return None
 return min(v,key=lambda x:abs(x-t))
def triplets(seq,window=120):
 if len(seq)!=3 or any(list(s)!=sorted(set(s))for s in seq):raise ValueError('three distinct sorted series required')
 out=[]
 for t in seq[0]:
    y=[t,nearest(seq[1],t),nearest(seq[2],t)]
    if None in y or max(y)-min(y)>window:continue
    if all(nearest(seq[j],k)==u for i,k in enumerate(y) for j,u in enumerate(y) if i!=j):out.append(tuple(y))
 assert all(len({v[j]for v in out})==len(out)for j in range(3));return out
def sample(a,n=24):
 k=min(n,len(a))
 return [a[(2*j+1)*len(a)//(2*k)]for j in range(k)]
def calc(d):
 from collections import Counter
 out={};by={}
 for a in 'OMSJX':
    groups={};all=Counter()
    def fm(z):return {**z,'f50':2*z['t50']/max(1,z['pred']+z['gt']),'f75':2*z['t75']/max(1,z['pred']+z['gt'])}
    for k,v in d['groups'].items():groups[k]=fm(v[a]);all.update(v[a])
    out[a]=fm(all);by[a]=groups
 x,s=out['X'],out['S'];g=[x['ae']<=.95*s['ae'] and x['ae']<s['ae'],all(by['X'][k]['ae']<=by['S'][k]['ae']for k in d['groups']),x['joint']>=max(1,s['joint']),x['f50']>=s['f50'] and all(by['X'][k]['f50']>=by['S'][k]['f50']-.005 for k in d['groups']),x['f75']>=s['f75']-.002,x['complete']>=max(1,s['complete'])];return dict(total=out,by=by,criteria=g)

