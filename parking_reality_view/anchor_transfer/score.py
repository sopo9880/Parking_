"""Only after predictions and controls are frozen, join with public evaluation references."""
import sys,json
from pathlib import Path
from paths import CACHE,REPORT,models,sha,dump
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'clock_geometry'))
from parking_refs import load,match
from collections import Counter

def score_rows(rows,refs):
    out=[]; total={m:Counter(dict(same=0,wrong=0,unknown=0,strict_same=0,strict_wrong=0,pairs_same=0,pairs_answer=0,novel=0,held_recovered=0)) for m in 'TALN'}
    for r in rows:
        a,b=r['a'],r['b']
        (x,sx),(y,sy)=refs[a],refs[b]
        si,sj=map(set,zip(*r['seeds'])) if r['seeds'] else (set(),set())
        free=len({v for k,v in x.items() if k not in si}&{v for k,v in y.items() if k not in sj})
        hold=set(map(tuple,r['hold']))
        row=dict(pair=[a,b],third=r['c'],seeds=len(si),held=len(hold),eligible_common=free,methods={})
        for m,pred in r['novel'].items():
            d=Counter()
            for i,j in pred:
                assert i not in si and j not in sj
                if i not in x or j not in y:d['unknown']+=1
                elif x[i]==y[j]:d['same']+=1;d['strict_same']+=int(i in sx and j in sy)
                else:d['wrong']+=1;d['strict_wrong']+=int(i in sx and j in sy)
            d['pairs_same']=int(d['same']>0);d['pairs_answer']=int(len(pred)>0);d['novel']=len(pred)
            d['held_recovered']=len(hold&set(map(tuple,r['check'].get(m,[])))) if m!='N' else 0
            row['methods'][m]=dict(d);total[m].update(d)
        out.append(row)
    t={m:dict(c) for m,c in total.items()};l=t['L']
    criteria=[l['same']>=5,l['pairs_same']>=2,10*l['same']>=9*(l['same']+l['wrong']) and l['same']+l['wrong']>0,
              l['same']>=t['A']['same']+2,l['same']>=t['N']['same']+3,l['strict_same']>=3]
    return dict(pairs=len(rows),total_support=sum(r['seeds'] for r in out),total_held=sum(r['held'] for r in out),
        eligible_common=sum(r['eligible_common'] for r in out),totals=t,criteria=criteria,by_pair=out)
def main():
    f=CACHE/'frozen.json';h=sha(f);assert h==(CACHE/'seal.txt').read_text()
    md=models();boxes,_=load();refs={}
    for m in md.values():
        for c,anchors in m['locations'].items():
            if int(c) not in refs:refs[int(c)]=match(anchors,boxes[int(c)])[:2]
    obj=score_rows(json.loads(f.read_bytes()),refs);obj['frozen_sha256']=h
    dump(REPORT/'results.json',obj);print(json.dumps({k:v for k,v in obj.items() if k!='by_pair'}))
if __name__=='__main__':main()
