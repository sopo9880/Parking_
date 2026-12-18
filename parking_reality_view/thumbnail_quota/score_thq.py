from th_io import *
from scipy.optimize import linear_sum_assignment
def hits(a,b):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
 if not len(a) or not len(b):return 0
 wh=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2]));I=wh.prod(2);U=(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)-I;ok=(I>=.5*U);i,j=linear_sum_assignment(-ok.astype(int));return int(ok[i,j].sum())
def main():
 f=C/'choices.json';assert sha(f)==(C/'seal.txt').read_text();choice=json.loads(f.read_bytes());check(DET);check(LAB);pred=json.loads(DET.read_bytes());data={}
 with zipfile.ZipFile(LAB) as z:
  for c in range(6):
   for j in range(121):
    gt=targets(z,c,j+122);bb=np.array(pred[f'{c}:{j}:-1']).reshape(-1,6)[:,:4];tp=hits(gt,bb);data[c,j]=dict(hit=tp,unmatched=len(bb)-tp,miss=len(gt)-tp,calls=1)
 out={}
 for g,z in choice.items():
  tri=tuple(map(int,g));oracle=[]
  for j in range(0,120,3):
   q=min(permutations(tri),key=lambda v:(-sum(data[c,j+i]['hit'] for i,c in enumerate(v)),v));oracle.extend(q)
  oracle.append(tri[0]);z['O']=oracle;out[g]={}
  def agg(cj):
   cnt=Counter()
   for c,j in cj:cnt.update(data[c,j])
   return cnt
  for arm,seq in z.items():
   assert len(seq)==121 and all(set(seq[k:k+3])==set(tri) for k in range(0,120,3)) and seq[-1]==tri[0]
   out[g][arm]=dict(total=agg([(c,j) for j,c in enumerate(seq)]),camera={c:agg([(k,j) for j,k in enumerate(seq) if k==c]) for c in tri})
  out[g]['ALL']=dict(total=agg([(c,j) for j in range(121) for c in tri]))
 def s(a,k):return sum(x[a]['total'][k] for x in out.values())
 T=s('Z','hit');Q=s('Q','hit');H=s('O','hit');crit=[T>=1.05*Q,all(x['Z']['total']['hit']>x['Q']['total']['hit'] for x in out.values()),T>=1.01*s('B','hit'),T>=1.01*s('D','hit'),(s('Z','unmatched')-s('Q','unmatched'))/242<=.1,H>Q and 4*(T-Q)>=H-Q]
 dump(O/'results.json',dict(groups=out,criteria=crit,choice_sha=sha(f)));print(crit,[(a,s(a,'hit'),s(a,'unmatched'),s(a,'miss')) for a in ['Q','B','Z','D','O','ALL']])
if __name__=='__main__':main()
