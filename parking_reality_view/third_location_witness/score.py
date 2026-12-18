from collections import Counter,defaultdict
import json,sys
from shared import P,C,OUT,dump,sha
sys.path.insert(0,str(P.parent/'anchor_transfer'));from paths import models
sys.path.insert(0,str(P.parent/'clock_geometry'));from parking_refs import load,match

def labels_for(a,i,b,j,c,k,h):
    end='unverified' if i not in a or j not in b else 'same' if a[i]==b[j] else 'different'
    if k<0:return end,'absent'
    values=[a.get(i),b.get(j),c.get(k),c.get(h)]
    assigned={v for v in values if v is not None}
    third='different' if len(assigned)>1 else 'unverified' if None in values else 'same'
    return end,third
def tabulate(rows,refs):
    sums={};sets=defaultdict(set);by=[]
    for r in rows:
        a,b,c=r['a'],r['b'],r['c'];pair=dict(a=a,b=b,c=c,primary=r['primary'],by={})
        for mode,preds in r['choices'].items():
            cnt=Counter()
            for i,j,k,h in preds:
                e,t=labels_for(refs[a],i,refs[b],j,refs[c],k,h);cnt['end_'+e]+=1;cnt['third_'+t]+=1
                sets[mode].add((a,i,b,j))
            cnt['n']=len(preds);cnt['answered_pairs']=int(len(preds)>0)
            pair['by'][mode]=dict(cnt)
        by.append(pair)
    for key,subset in [('primary',[r for r in by if r['primary']]),('all',by)]:
        sums[key]={}
        for m in ('D','Q','W','G','N','E'):
            c=Counter()
            for r in subset:c.update(r['by'][m])
            sums[key][m]=dict(c)
    w,q,n=(sums['primary'][m] for m in ('W','Q','N'))
    check=[w['n']>=5,w['answered_pairs']>=2,w['n']>0 and 5*w.get('third_same',0)>=4*w['n'],w['n']>0 and w.get('end_different',0)==0,
            w.get('end_same',0)>=q.get('end_same',0)+1,w.get('third_same',0)>=n.get('third_same',0)+3]
    return dict(summary=sums,criteria=check,distinct_endpoints_all_configurations={k:len(v) for k,v in sets.items()},pairs=by)
def main():
    f=C/'frozen.json';assert sha(f)==(C/'seal.txt').read_text()
    models_=models();boxes,_=load();ref={}
    for m in models_.values():
        for key,bb in m['locations'].items():
            k=int(key)
            if k not in ref:ref[k]=match(bb,boxes[k])[0]
    r=tabulate(json.loads(f.read_bytes()),ref);r['frozen_sha256']=sha(f);dump(OUT/'results.json',r)
    print(json.dumps({k:v for k,v in r.items() if k!='pairs'}))
if __name__=='__main__':main()
