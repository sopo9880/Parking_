from th_io import *
def one(a,b):
 graph=[]
 for x,y,X,Y in a:
  ok=[]
  for j,(u,v,U,V) in enumerate(b):
   I=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
   if 3*I>=(X-x)*(Y-y)+(U-u)*(V-v):ok.append(j)
  graph.append(ok)
 mate={}
 def aug(i,seen):
  for j in graph[i]:
   if j in seen:continue
   seen.add(j)
   if j not in mate or aug(mate[j],seen):mate[j]=i;return True
  return False
 return sum(aug(i,set()) for i in range(len(a)))
def go():
 check(IMG);check(LAB);check(DET);sched=json.loads((C/'choices.json').read_bytes());rr=json.loads((C/'feature-ranks.json').read_bytes());res=json.loads((O/'results.json').read_bytes());assert sha(C/'choices.json')==res['choice_sha'];ranks={};scenes=Counter()
 with zipfile.ZipFile(IMG) as z:
  for c in range(6):
   stack=np.stack([thumb(z,c,i) for i in range(1,243)]).astype(np.int32);bg=np.sort(stack[:121],axis=0)[60];d=stack-bg;center=np.median(d.reshape(242,-1),axis=1);a=np.abs(d).reshape(242,-1).sum(1)/4176;b=np.minimum(48,np.abs(d-center[:,None,None])).reshape(242,-1).sum(1)/4176
   for t in range(120,242):
    ranks[c,t]=[int(np.count_nonzero(v[:121]<v[t])*2+np.count_nonzero(v[:121]==v[t])) for v in (a,b)]
    assert ranks[c,t]==(rr['old'][str(c)] if t==120 else rr['rows'][t-121][str(c)]);scenes['ranks']+=2
 pp=json.loads(DET.read_bytes());cells={}
 with zipfile.ZipFile(LAB) as zz:
  for c in range(6):
   for j in range(121):
    aa=targets(zz,c,j+122);bb=np.asarray(pp[f'{c}:{j}:-1']).reshape(-1,6)[:,:4];m=one(aa,bb);cells[c,j]=Counter(hit=m,calls=1,miss=len(aa)-m,unmatched=len(bb)-m);scenes['frames']+=1
 for g,s in sched.items():
  cams=list(map(int,g));got={a:[] for a in 'QBZD'}
  for t in range(121):
   for mode,seq in got.items():
    opts=[c for c in cams if c not in seq[t-t%3:t]];ix=0 if mode=='B' else 1;j=(120 if mode=='D' else 121)+t
    sel=cams[t%3] if mode=='Q' or t==120 else sorted(opts,key=lambda c:(-ranks[c,j][ix],c))[0];seq.append(sel)
  assert got==s;got['O']=[]
  for t in range(0,120,3):
   scores=[(sum(cells[c,t+k]['hit']for k,c in enumerate(p)),p)for p in permutations(cams)];mx=max(a for a,b in scores);got['O'].extend(min(p for a,p in scores if a==mx))
  got['O'].append(cams[0])
  for arm,seq in got.items():
   by={c:Counter() for c in cams}
   for i,c in enumerate(seq):by[c].update(cells[c,i])
   z=res['groups'][g][arm];assert all(v==Counter(z['camera'][str(c)])for c,v in by.items());assert sum(by.values(),Counter())==Counter(z['total']);scenes['choices']+=len(seq)
  assert sum((cells[c,t] for c in cams for t in range(121)),Counter())==Counter(res['groups'][g]['ALL']['total'])
 z=res['groups'];s=lambda m,k:sum(v[m]['total'][k] for v in z.values());H=s('O','hit');A=s('Z','hit');Q=s('Q','hit')
 chk=[A/Q>=1.05,min(v['Z']['total']['hit']-v['Q']['total']['hit'] for v in z.values())>0,A/s('B','hit')>=1.01,A/s('D','hit')>=1.01,(s('Z','unmatched')-s('Q','unmatched'))<=24.2,H>Q and (A-Q)/(H-Q)>=.25];assert chk==res['criteria'];out=dict(mismatches=0,rank_checks=scenes['ranks'],selected_and_oracle_choices=scenes['choices'],labelled_full_frames=scenes['frames']);dump(O/'audit.json',out);print(out)
if __name__=='__main__':go()
