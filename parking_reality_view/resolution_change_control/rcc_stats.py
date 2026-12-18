from collections import Counter
def sign(x):return int(x>0)-int(x<0)
def tally(d,y):
    dy=[int(b)-int(a) for a,b in zip(y,y[1:])];n=len(dy);assert n==len(d['P']);out={}
    for a in ('P','A','X'):
        v=d[a];z=Counter(n=n,zero=sum(t==0 for t in dy),changed=sum(t!=0 for t in dy),false=sum(t==0 and j!=0 for t,j in zip(dy,v)),sign_ok=sum(t!=0 and sign(t)==sign(j) for t,j in zip(dy,v)),exact_changed=sum(t!=0 and t==j for t,j in zip(dy,v)),ae=sum(abs(j-t) for j,t in zip(v,dy)),switches=sum(d['switch']),switch_effect=sum(x!=0 for x in d['shift']),fixed_scene_contribution=sum(x==0 and k!=0 and y==0 for x,k,y in zip(d['scene'],d['shift'],dy)),mixed=sum(x!=0 and k!=0 and y==0 for x,k,y in zip(d['scene'],d['shift'],dy)));out[a]=dict(z)
    return out
def merge(ls):
    out={}
    for a in 'PAX':
        z=Counter()
        for v in ls:z.update(v[a])
        out[a]=dict(z)
    return out
def calc(d):
 f={k:merge(v['parts'])for k,v in d['field'].items()};p={k:merge(v) for k,v in d['public'].items()};P,X='P','X';r,s=f['R'],f['S']
 b=[r[P]['n']==s[P]['n']==279 and len(p)==2 and all(v[P]['n']>0 for v in p.values()) and sum(v['n']for v in d['still'].values())==192 and d['crossed'],r[X]['false']<=.85*r[P]['false'],s[X]['false']<=.9*s[P]['false'],all(v[X]['sign_ok']>=v[P]['sign_ok']-1 and v[X]['ae']<=v[P]['ae']for v in f.values()),all(v[X]['sign_ok']>=v[P]['sign_ok']-1 and v[X]['ae']<=v[P]['ae'] for v in p.values()),all(abs(end)<=1 and mx<=2 for v in d['field'].values() for end,mx in v['drift'])]
 return dict(field=f,public=p,criteria=b)

