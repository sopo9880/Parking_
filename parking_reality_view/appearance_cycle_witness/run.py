from pathlib import Path
import os,sys,json,hashlib
from cycle import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/appearance-cycle-witness';S=Path(os.environ['LOCALAPPDATA'])/'ParkingAppearanceCycleWitness01';E=S.parent/'ParkingCoarseEmbeddingTransfer01';C=S.parent/'ParkingCrossviewColourSignature01';PRE=P.parent/'reports/coarse-embedding-transfer/seal.json'
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(d,sort_keys=True,indent=1)+'\n').encode())
def code():return {n:hs((P/n).read_bytes())for n in ('run.py','cycle.py','protocol.md')}
def freeze():
 seal=rd(PRE);assert seal['vectors']==hs((E/'vectors.npz').read_bytes())and seal['ranks']==hs((E/'ranks.json').read_bytes())
 with np.load(E/'vectors.npz',allow_pickle=False)as f:keys=f['keys'].tolist();v=f['C']
 ix={k:i for i,k in enumerate(keys)};pools={};top={};marg={}
 for pair,rr in rd(E/'ranks.json').items():
  a,b=map(int,pair.split('>'));s=sorted(x for x,d in rr);assert pools.setdefault(a,s)==s
  for x,d in rr:
   ns=d['C'];top[x,b]=ns[0];diff=float(v[ix[x]]@(v[ix[ns[0]]]-v[ix[ns[1]]]));assert diff>=-1e-8;marg[x,b]=diff
 out={f'{a}>{b}|{c}':decisions(pools,top,marg,a,b,c)for a,b,c in permutations((1,2,3,4),3)};wr(S/'flags.json',out);wr(O/'seal.json',dict(code=code(),parent=hs(PRE.read_bytes()),pred=hs((S/'flags.json').read_bytes()),groups=len(out)))
def score():
 s=rd(O/'seal.json');assert s['pred']==hs((S/'flags.json').read_bytes())and s['code']==code()and s['parent']==hs(PRE.read_bytes())
 old=rd(P.parent/'reports/crossview-colour-signature/seal.json');assert old['crop_selection_hash']==hs((C/'features.json').read_bytes());meta=rd(C/'features.json');g={k:i for i,c,k,p,a in meta};cam={k:c for i,c,k,p,a in meta};p=rd(S/'flags.json');keys={r[0]for rows in p.values()for r in rows};pop={c:{g[k]for k in keys if cam[k]==c}for c in (1,2,3,4)}
 out={};uniq={a:set()for a in ARMS}
 for k,rr in p.items():
  a,b,c=map(int,(k[0],k[2],k[4]));rows={j:{n:0 for n in 'n positive target_and_witness answered hit triple_hit wrong_absent wrong_present hit_without_witness'.split()}for j in ARMS}
  # Independent count of distinct nearest-neighbour 3-cliques equals accepted forward U tuples.
  links={(r[0],r[1],r[2])for r in rr if r[3]['U']};rev={(r[1],r[0],r[2])for r in p[f'{b}>{a}|{c}']if r[3]['U']};rot={(r[2],r[0],r[1])for r in p[f'{b}>{c}|{a}']if r[3]['U']};assert links==rev==rot
  for x,y,z,flags,conf in rr:
   assert (cam[x],cam[y],cam[z])==(a,b,c);pos=g[x]in pop[b];wit=g[x]in pop[c];hit=g[x]==g[y];tri=hit and g[x]==g[z]
   for arm,v in flags.items():
    w=rows[arm];w['n']+=1;w['positive']+=pos;w['target_and_witness']+=pos and wit
    if v:
     w['answered']+=1;w['hit']+=hit;w['triple_hit']+=tri;w['wrong_absent']+=not pos;w['wrong_present']+=pos and not hit;w['hit_without_witness']+=hit and not wit
     if hit:uniq[arm].add((x,y))
  out[k]=rows
 d=dict(rows=out,distinct_correct_directed_pairs={a:len(z)for a,z in uniq.items()});wr(O/'measurements.json',d);q=aggregate(out);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
