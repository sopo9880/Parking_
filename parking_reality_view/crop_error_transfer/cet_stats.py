def rank_evidence(scores,y):
 from collections import Counter
 from math import ceil
 idx=sorted(range(len(y)),key=lambda i:(-scores[i],i));n=len(idx);budget=ceil(.1*n);tp=0;proof=[];j=0
 while j<n:
    k=j+1
    while k<n and scores[idx[k]]==scores[idx[j]]:k+=1
    t=sum(y[idx[l]] for l in range(j,k));tp+=t
    if t:proof.append((k,tp,t))
    j=k
 ap=sum(r/n0*d for n0,r,d in proof)/tp if tp else None
 # Independent direct threshold counts, no ranked scan.
 if tp:
    by=Counter(scores[i] for i in range(n) if y[i]);ap2=sum(count*sum(y[i] for i in range(n) if scores[i]>=t)/sum(s>=t for s in scores) for t,count in by.items())/tp;assert abs(ap-ap2)<1e-12
 return dict(n=n,errors=sum(y),budget=budget,hits=sum(y[i] for i in idx[:budget]),proof=proof,ap=ap)
def calc(groups):
 arms='FAC';ap={k:sum(r[k]['ap'] for r in groups.values())/len(groups) for k in arms};hits={k:sum(r[k]['hits'] for r in groups.values())for k in arms}
 flags=[all(r['F']['errors']>=15 for r in groups.values()),ap['C']-ap['F']>=.05,all(r['C']['ap']>=r['F']['ap'] for r in groups.values()),hits['C']-hits['F']>=5,all(r['C']['hits']>=r['F']['hits'] for r in groups.values()),ap['C']-ap['A']>=.02]
 return dict(macro_ap=ap,hits=hits,criteria=flags)
