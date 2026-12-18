import json,sys
from collections import Counter,defaultdict
from vep_io import P,C,O,sha,dump,ancestors
ancestors()
from paths import models
from parking_refs import load,match

def main():
    f=C/'frozen.json';assert sha(f)==(C/'seal.txt').read_text();z=json.loads(f.read_bytes());ref={};md=models();boxes,truth=load()
    for tri in ('1-2-3','4-5-6','7-8-9'):
        for k,bb in md[tri]['locations'].items():ref[int(k)]=match(bb,boxes[int(k)])[0]
    detail=defaultdict(lambda:defaultdict(Counter));counts=Counter()
    for r in z['rows']:
        c,i,d,t=(r[k] for k in ('c','i','d','t'));counts['proposed_all']+=1
        if i not in ref[c] or (c,d,t) not in truth:counts['unscored']+=1;continue
        actual=truth[c,d,t][ref[c][i]];group=1+(c-1)//3
        for scope in ('all','cam'+str(c),'group'+str(group)):
            for method,on in [('A',True),('V',r['v']),('Q',r['q'])]:
                out=detail[scope][method];out['proposed']+=1;out['eligible']+=r['eligible']
                out[('allow_' if on else 'hold_')+('occupied' if actual else 'vacant')]+=1
    M=detail['all'];base=json.loads((P.parent/'reports/peer-blackout/results.json').read_bytes())['counts']['all']['C'];base_err=base['fp']+base['fn']
    allowed=lambda m:M[m]['allow_vacant']+M[m]['allow_occupied'];correct=M['V']['allow_vacant'];harm=M['V']['allow_occupied']
    assert M['A']['allow_vacant']==253 and M['A']['allow_occupied']==544
    crit=[allowed('V')>=100,allowed('V')>0 and 4*correct>=3*allowed('V'),100*correct>=60*253,
          100*(base_err-correct+harm)<=99*base_err,correct>=M['Q']['allow_vacant']+10,
          sum(detail['group'+str(g)]['V']['allow_vacant']>detail['group'+str(g)]['V']['allow_occupied'] for g in range(1,4))>=2]
    out=dict(frozen_sha256=sha(f),counts=counts,detail=detail,criteria=crit,base_errors=base_err,final_errors=base_err-correct+harm,images=z['images'],profiles=z['profiles'],eligible_profiles=z['eligible_profiles'],peer_crops=z['peer_crops'])
    dump(O/'results.json',out);print(M,counts,crit,'errors',base_err,base_err-correct+harm)
if __name__=='__main__':main()
