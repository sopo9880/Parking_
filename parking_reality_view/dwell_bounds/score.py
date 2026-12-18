from db_io import *
from db_stats import calc
from collections import Counter
KEYS='candidate sparse_censored dense_censored true_long merge avoid bad_good good kept_good outside unknown long_seen width_ticks twice_abs_mid_ticks'.split()
def tally(s,vec,x,q,d,z):
 ix,events,cens=truth(s);z['dense_censored']+=cens;z['true_long']+=sum(length>=50 and complete for length,complete in events.values());seen=set();seq,cnt=q;z['sparse_censored']+=cnt
 for n0,a,b,n1,flag in seq:
    z['candidate']+=1;ts=np.arange(a,b+1,d);v=np.diff(x[ts],axis=0);cap=.25*d/25+.001;test=bool(np.any(np.sum(v*v,axis=1)>cap*cap));assert test==flag;assert s[n0]==0 and s[n1]==0 and np.all(s[ts]==1)
    if np.any(s[n0:n1+1]<0):z['unknown']+=1;continue
    labels=set(ix[ts]);merged=len(labels)>1;assert merged==bool(np.any(s[a:b+1]==0));
    if merged:z['merge']+=1;z['avoid']+=flag;continue
    ind=labels.pop();length,complete=events[ind];assert complete;z['good']+=1;z['bad_good']+=flag
    if flag:continue
    lower=b-a+1;upper=n1-n0-1;z['kept_good']+=1;z['outside']+=not(lower<=length<=upper);z['width_ticks']+=upper-lower;z['twice_abs_mid_ticks']+=abs(lower+upper-2*length)
    if length>=50:seen.add(ind)
 z['long_seen']+=len(seen)
def main():
 seal=json.loads((S/'seal.json').read_bytes());by={'am':{},'pm':{}};stats=Counter();all0={}
 for n,h in zip(TEST,seal['candidates'],strict=True):
    raw,static=data(n);stats['static_scene_entries']+=static;stats['agent_scene_entries']+=raw.shape[1];b=(S/f'cand-{n:02}.json').read_bytes();assert hashlib.sha256(b).hexdigest()==h;seq=json.loads(b);coh=by['am' if n in AM else 'pm'];assert len(seq)==raw.shape[1]
    for c,obs in enumerate(seq):
        x=raw[:,c];s=state(x);assert len(obs)==len(CONDS)
        for (d,off),q in zip(CONDS,obs):
            k=f'{d}/{off}';z=coh.setdefault(k,Counter({j:0 for j in KEYS}));tally(s,None,x,q,d,z)
 for d,off in CONDS:
    k=f'{d}/{off}';all0[k]={j:by['am'][k][j]+by['pm'][k][j] for j in KEYS}
 pub=dict(all=all0,strata=by,code=seal['code'],inventory=dict(stats));out=calc(pub)
 for n,z in [('measurements',pub),('summary',out)]:(OUT/(n+'.json')).write_text(json.dumps(z,indent=1)+'\n','utf8',newline='\n');
 print('results',out,dict(stats));print(all0)
if __name__=='__main__':main()

