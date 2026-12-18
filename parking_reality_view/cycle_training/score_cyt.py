from cy_io import *
def main():
 f=C/'policies.json';assert sha(f)==(C/'seal.txt').read_text();q=json.loads(f.read_bytes());tr,full=truth();old=json.loads((R/'reports/sampling-headroom/results.json').read_bytes());rows={}
 for g,dic in q['cycles'].items():
  s,dd=g.split('-');d=int(dd);tri=list(map(int,s));m={};den={str(c):len(full[c]) for c in tri}
  for arm,pattern in dic.items():
   nums=[]
   for off in range(d):
    cuts=list(range(330+off,600,d));seq=[pattern[j%6] for j in range(len(cuts))];assert len(set(seq))==3 and all(len(set(seq[j:j+6]))==3 for j in range(len(seq)-5));u={c:set() for c in tri}
    for t,c in zip(cuts,seq):u[c].update(tr[c,t])
    nums.append(dict(view=sum(map(len,u.values())),unique=len(set.union(*u.values())),camera={str(c):len(u[c]) for c in tri},reads={str(c):seq.count(c) for c in tri}))
   m[arm]=dict(offset_zero=nums[0],phase_sums=dict(view=sum(b['view'] for b in nums),unique=sum(b['unique'] for b in nums)),code=''.join(map(str,pattern)))
  hi=next(v['feasible'] for v in old['rows'] if v['objective']=='P' and v['trio']==s and v['period']==d);assert max(m[a]['offset_zero']['view'] for a in m)<=hi;rows[g]=dict(den=den,arms=m,bound=hi)
 def sums(d,a):return sum(v['arms'][a]['offset_zero']['view'] for g,v in rows.items() if g.endswith('-'+str(d)))
 ss=[v for g,v in rows.items() if g.endswith('-8')];H=sum(v['bound'] for v in ss);T=sums(8,'T');Q=sums(8,'Q')
 crit=[H>Q and 4*(T-Q)>=H-Q,T>=1.02*sums(8,'R'),T>=1.02*sums(8,'V'),sum(v['arms']['T']['offset_zero']['view']>v['arms']['Q']['offset_zero']['view'] for v in ss)>=3,all(20*(v['arms']['Q']['offset_zero']['camera'][k]-v['arms']['T']['offset_zero']['camera'][k])<=n for v in ss for k,n in v['den'].items()),sums(4,'T')>=sums(4,'Q')]
 r=dict(rows=rows,criteria=crit,training={k:q[k] for k in q if k!='cycles'},policy_sha=sha(f));dump(O/'results.json',r);print(crit,[(a,sums(4,a),sums(8,a)) for a in ['Q','R','T','V']])
if __name__=='__main__':main()
