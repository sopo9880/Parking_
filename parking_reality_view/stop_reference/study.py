from pathlib import Path
import os,sys,json,hashlib,collections
P=Path(__file__).resolve().parent;O=P.parent/'reports/stop-reference';sys.path.insert(0,str(P.parent/'dwell_bounds'))
from db_io import data,TEST,truth,propose,AM
from definitions import *
from ds_stats import calc
from collections import Counter
KEYS='long valid positive candidate merge avoid good bad_good seen censored unknown'.split()
def real_one(x,s):
 ix,records,cen=truth(s);ev=[(i,i+n-1) for i,(n,ok) in records.items() if ok and n>=50];t=np.arange(0,len(x),125);props,_=propose(t,x[t],s[t]);z=Counter({k:0 for k in KEYS});z.update(long=len(ev),valid=int((s!=-1).sum()),positive=int((s==1).sum()),candidate=len(props),censored=cen);used=set()
 for n0,a,b,n1,flag in props:
    if np.any(s[n0:n1+1]<0):z['unknown']+=1;continue
    ts=np.arange(a,b+1,125);ls=set(ix[ts]);assert (len(ls)>1)==bool(np.any(s[a:b+1]==0))
    if len(ls)>1:z['merge']+=1;z['avoid']+=flag
    else:
        a=ls.pop();n,ok=records[a];assert ok;z['good']+=1;z['bad_good']+=flag
        if n>=50 and not flag:used.add(a)
 z['seen']+=len(used);return ev,z
def synthetic():
 rng=np.random.default_rng(21341);n=4*20*25+1;t=np.arange(n-1);moving=(t%(20*25)>=8*25)&(t%(20*25)<12*25);base=np.c_[np.r_[0,np.cumsum(moving*.04)],np.zeros(n)];ref=np.r_[False,~moving];res={tag:{k:Counter({'tp':0,'fp':0,'fn':0,'tn':0}) for k in METHODS} for tag in ['clean','jitter']}
 for i in range(64):
    noise=rng.normal(0,.015,base.shape)
    for tag,x in [('clean',base),('jitter',base+noise)]:
        for k,v in definitions(x).items():
            o=v>=0;z=res[tag][k];z['tp']+=int(np.sum((v==1)&ref));z['fp']+=int(np.sum((v==1)&~ref));z['fn']+=int(np.sum((v==0)&ref));z['tn']+=int(np.sum((v==0)&~ref));assert o.sum()==len(v)-10
 c=np.arange(501)%10;c=np.c_[np.minimum(c,10-c)*.04,np.zeros(len(c))];res['cycle']={k:dict(positives=int((v==1).sum()),valid=int((v>=0).sum())) for k,v in definitions(c).items()};return res
def main():
 am={k:Counter({n:0 for n in KEYS}) for k in METHODS};pm={k:v.copy() for k,v in am.items()};vs={k:Counter({'union':0,'both':0,'match':0}) for k in 'TNM'};cl=0
 for n in TEST:
    raw,_=data(n);zs=am if n in AM else pm
    for c in range(raw.shape[1]):
        x=raw[:,c];ss=definitions(x);ev={}
        for k,s in ss.items():ev[k],q=real_one(x,s);zs[k].update(q);assert np.array_equal(s>=0,ss['A']>=0)
        for k in 'TNM':
            sa=ss['A']==1;sb=ss[k]==1;vs[k]['union']+=int((sa|sb).sum());vs[k]['both']+=int((sa&sb).sum());vs[k]['match']+=paired(ev['A'],ev[k]);
        cl+=1
    print('processed',n,flush=True)
 pub=dict(real={k:{j:am[k][j]+pm[k][j] for j in KEYS} for k in METHODS},strata=dict(am=am,pm=pm),vs=vs,synthetic=synthetic(),tracks=cl,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','definitions.py','study.py','ds_stats.py')});out=calc(pub)
 for n,z in [('measurements',pub),('summary',out)]:(O/(n+'.json')).write_text(json.dumps(z,indent=1)+'\n','utf8',newline='\n');
 print(out,pub['real'],vs,pub['synthetic']['cycle'])
if __name__=='__main__':main()

