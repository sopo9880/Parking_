from pgio import *
from collections import Counter
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();z=json.loads(f.read_bytes());sites={};cc=[]
 for sect,frames in z.items():
  tally={k:Counter() for k in 'AGYM'};nr=Counter();pframes=[];sequence={}
  for f0 in sp.imgs(sect,True):
   y=np.asarray(Image.open(f0));ref=tips(y==2);c=[category(y,*p) for p in ref];nr.update(c);p=frames[f0.name];m=pair(p['pts'],ref);t0=Counter()
   for arm,ii in p['arms'].items():
    for i in ii:
     k=c[m[i]] if i in m else 'unmatched';tally[arm][k]+=1;t0[arm]+=k=='pos'
   pframes.append(dict(t0));seq=f0.name.split('_')[0];sub=sequence.setdefault(seq,Counter());sub.update(dict(refpos=c.count('pos'),G=t0['G'],A=t0['A'],frames=1))
  precision=lambda co:co['pos']/max(1,co['pos']+co['neg']+co['unmatched']);rec=lambda co:co['pos']/max(1,nr['pos']);a,g,y,m=[tally[k] for k in 'AGYM'];bad=lambda t:t['unmatched']+t['neg'];cr=[precision(g)>=precision(a)+.10,a['pos']>0 and g['pos']>=.8*a['pos'],y['pos']>0 and g['pos']>=1.10*y['pos'],m['pos']>0 and g['pos']>=1.10*m['pos'],rec(g)>=.35,bad(a)>0 and bad(g)<=.5*bad(a)];cc.append(cr);sites[sect]=dict(ref=nr,methods=tally,rates={k:[precision(v),rec(v)] for k,v in tally.items()},by_sequence=sequence,per_frame=pframes,criteria=cr);print(sect,nr,tally,cr)
 dump(O/'results.json',dict(seal=sha(f),sites=sites,criteria=list(map(all,zip(*cc)))))
if __name__=='__main__':main()
