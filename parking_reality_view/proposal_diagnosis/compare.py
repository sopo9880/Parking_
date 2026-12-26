"""Single-image blind decisions. References here are earlier predictions, never labels."""
from supply import np
from rules import Set,support,proposals,with_self,g

ARMS=('A','M','V','S','H','N','T','R','J','K')


def bank(p,t):
    return {k:p['SN'][k]+p['H'][k]+t[k] for k in ('b','m')}


def pick(all_data,ids):
    return {k:[all_data[k][j]for j in ids] for k in ('b','m')}


def representatives(d,scores,own,mutual,reread):
    log=[]
    excluded=set()
    degree=np.zeros(len(scores),int)
    for i,j,_,hot,_,_ in d['pairs']:
        if hot:
            degree[[i,j]]+=1
    for i,j,codes,hot,_,_ in d['pairs']:
        if not hot:
            continue
        active=support(own,mutual,i,j)[0]
        replay=bool(reread[i,j]>.60)
        drop=None
        if degree[i]==degree[j]==1 and 2 not in codes and active==1 and replay:
            drop=i if scores[i]<scores[j] else j
            assert drop not in excluded
            excluded.add(drop)
        log.append([i,j,active,replay,drop])
    return [j for j in range(len(scores)) if j not in excluded],log


def policy(p,d,t,hw):
    # One common index space in order SN, H and independent T.
    original=Set.load({k:p['SN'][k]+p['H'][k] for k in ('b','m')},hw)
    y=original.p
    x=Set.load(t,hw)
    z=[g.blob(m,hw)for m in t['conditioned']]
    n=len(p['SN']['b'])
    assert len(y)==len(z)
    own=g.overlaps(y,x.p)
    both=with_self(x.p)
    second=with_self(z)
    r,log=representatives(d,original.b[:n,4],own,both,second)
    j=proposals(original,x,r,hw)[0]['S']
    k=proposals(original,x,d['idx']['S'],hw)[0]['S']
    old=d['idx']['V']
    new=sorted(set(d['idx']['B'])-set(old))
    table=g.overlaps([y[v]for v in new],[y[v]for v in old])
    pairs=[]
    for l,ix in enumerate(new):
        if not len(old):
            pairs.append([ix,None,0,0,0])
            continue
        pos=int(np.argmax(table[l]))
        q=old[pos]
        state=support(own,both,ix,q)[0]
        pairs.append([ix,q,float(table[l,pos]),float(second[ix,q]),state])
    for base,enh in ((r,j),(d['idx']['S'],k)):
        assert set(base)<=set(enh) and len(enh)==len(set(enh))
        assert all(u>=len(y)for u in set(enh)-set(base))
    return dict(idx=dict(R=r,J=j,K=k),representatives=log,extra=pairs)


def sets(p,d,item):
    t=item['T']
    masks=bank(p,t)
    out={a:pick(masks,d['idx'][a]) for a in ('A','M','V','S')}
    out.update(H=p['H'],T=t,N=item['N'])
    out.update({k:pick(masks,i) for k,i in item['result']['idx'].items()})
    assert set(out)==set(ARMS)
    return out
