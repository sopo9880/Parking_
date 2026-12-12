"""Compare the supplementary consensus with the pre-existing three-view output."""
from collections import Counter
from base import OUT, read, dump, sha
from steady import ROBUST,PREDICTED
from decomposition import facts,split
from parking_score import metrics,location_links
from parking_refs import load


def run():
    stamp=read('consensus-seal.json')
    if sha(OUT/ROBUST)!=stamp['output'] or sha(OUT/PREDICTED)!=stamp['base']:
        raise ValueError('Unsealed estimate')
    _,labels,mapper=facts()
    patches,_=load()
    src=read(ROBUST)
    links={}
    for status in ['retained','unstable']:
        pairs={tuple(map(tuple,edge)) for model in src['models'].values() for edge in model[status]}
        links[status]=location_links([dict(a=i,b=j) for i,j in pairs],mapper,patches)
    y=[];p=[];diagnostic=[];compare=Counter();sums=Counter()
    for original,stable in zip(read(PREDICTED)['table'],src['counts'],strict=True):
        keys=[(c,original['day'],t) for c,t in zip(original['cameras'],original['minutes'])]
        if not all(k in labels for k in keys):continue
        row=dict(original,guarded=stable['result'])
        parts=split(row,[labels[k] for k in keys],mapper,'guarded')
        sums.update(parts)
        y.append(parts['truth'])
        p.append(parts['total'])
        diagnostic.append(parts['known_count'])
        err=abs(p[-1]-y[-1])
        was=abs(original['guarded']['count']-y[-1])
        compare.update(changed=p[-1]!=original['guarded']['count'],improved=err<was,worse=err>was,
                       unstable=stable['order_sensitivity'][0]!=stable['order_sensitivity'][1])
    ret=dict(links=links,count=metrics(p,y),matched_domain_diagnostic=metrics(diagnostic,y),
             comparison=dict(compare),totals=dict(sums),prediction_hash=stamp['output'])
    dump('consensus.json',ret)
    for k,v in links.items():print(k,v)
    print(ret['count'],ret['matched_domain_diagnostic']['mae'],compare,dict(sums))


if __name__=='__main__':run()
