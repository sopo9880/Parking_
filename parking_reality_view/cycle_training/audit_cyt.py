from itertools import product
from scipy.optimize import linear_sum_assignment
from cy_io import *
def retrack():
 raw=train();fr={};num=0;links=0
 for c in range(1,5):
  last=[];tokens=[]
  for t in range(4050):
   current=sorted(raw.get((c,t),[]));weights=np.zeros((len(last),len(current)))
   for i,(x,y,w,h) in enumerate(last):
    for j,(u,v,s,l) in enumerate(current):
     I=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+l)-max(y,v));over=I/(w*h+s*l-I)
     if over>=.30:weights[i,j]=1+min(len(last),len(current))+over
   ii,jj=linear_sum_assignment(weights,maximize=True);assignment={b:tokens[a] for a,b in zip(ii,jj) if weights[a,b]>0};links+=len(assignment);tok=[]
   for j in range(len(current)):
    if j not in assignment:num+=1;assignment[j]=num
    tok.append(assignment[j])
   last,tokens=current,tok
   if t%15==0:fr[c,t//15]=set(tok)
 return fr,num,links
def main():
 frozen=json.loads((C/'policies.json').read_bytes());r=json.loads((O/'results.json').read_bytes());assert r['policy_sha']==sha(C/'policies.json');f,num,links=retrack();assert (num,links)==(frozen['fragments'],frozen['geometric_link_steps']);tr,full=truth();choices=0;phase_checks=0
 for g,sol in frozen['cycles'].items():
  s,p=g.split('-');tri=list(map(int,s));p=int(p);v=r['rows'][g];vals={}
  for q in product(tri,repeat=6):
   if set(q)!=set(tri):continue
   distinct=volume=0
   for off in range(p):
    xs=[f[q[j%6],t] for j,t in enumerate(range(off,270,p))];distinct+=len(set.union(*xs));volume+=sum(map(len,xs))
   vals[q]=(distinct,volume);choices+=1
  rot=[q for q in vals if q[:3]==q[3:]];chosen={'R':min(rot,key=lambda q:(-vals[q][0],q)),'T':min(vals,key=lambda q:(-vals[q][0],q)),'V':min(vals,key=lambda q:(-vals[q][1],q)),'Q':tuple(tri*2)}
  for a,q in chosen.items():
   assert list(q)==sol[a];z=v['arms'][a];view=unique=0
   for off in range(p):
    stamp=range(330+off,600,p);cc=[q[j%6] for j in range(len(stamp))];toks={(c,k) for t,c in zip(stamp,cc) for k in tr[c,t]};uv={k for c,k in toks};view+=len(toks);unique+=len(uv);phase_checks+=1
    if not off:
     assert z['offset_zero']==dict(view=len(toks),unique=len(uv),camera={str(c):sum(vv==c for vv,k in toks) for c in tri},reads={str(c):cc.count(c) for c in tri})
   assert z['phase_sums']==dict(view=view,unique=unique)
 assert choices==r['training']['patterns_scored'];out=dict(mismatches=0,pattern_scores=choices,phase_arm_checks=phase_checks,training_fragments=num,geometry_steps=links);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
